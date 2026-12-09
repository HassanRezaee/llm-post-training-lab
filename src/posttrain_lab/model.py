"""Decoder-only Transformer and native low-rank adaptation (LoRA)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    context: int = 80
    width: int = 64
    layers: int = 2
    heads: int = 4
    dropout: float = .0

    def __post_init__(self):
        if self.width % self.heads or self.context < 8 or self.vocab_size < 16:
            raise ValueError("Invalid Transformer dimensions")


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.heads = cfg.heads
        self.qkv = nn.Linear(cfg.width, 3*cfg.width, bias=False)
        self.out = nn.Linear(cfg.width, cfg.width, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x):
        b, t, c = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = (z.reshape(b, t, self.heads, c//self.heads).transpose(1, 2) for z in (q,k,v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                             dropout_p=self.dropout if self.training else 0.)
        return self.out(y.transpose(1,2).contiguous().reshape(b,t,c))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.width)
        self.attn = Attention(cfg)
        self.norm2 = nn.LayerNorm(cfg.width)
        self.mlp = nn.Sequential(nn.Linear(cfg.width, cfg.width*4, bias=False),
                                 nn.GELU(), nn.Linear(cfg.width*4, cfg.width, bias=False),
                                 nn.Dropout(cfg.dropout))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class Decoder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.config = cfg
        self.token = nn.Embedding(cfg.vocab_size, cfg.width)
        self.position = nn.Embedding(cfg.context, cfg.width)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(cfg.width)
        self.head = nn.Linear(cfg.width, cfg.vocab_size, bias=False)
        self.apply(self._init)

    @staticmethod
    def _init(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=.02)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)

    def hidden(self, tokens):
        if tokens.shape[1] > self.config.context:
            raise ValueError("Sequence exceeds context")
        x = self.token(tokens) + self.position(torch.arange(tokens.shape[1], device=tokens.device))
        for block in self.blocks:
            x = block(x)
        return self.norm(x)

    def forward(self, tokens, positions=None):
        x = self.hidden(tokens)
        if positions is not None:
            x = x.gather(1, positions.unsqueeze(-1).expand(-1,-1,x.shape[-1]))
        return self.head(x)


class LoRALinear(nn.Module):
    """Freeze W and learn ΔW=(alpha/r)BA; B starts at zero."""
    def __init__(self, base: nn.Linear, rank: int, alpha: float | None = None):
        super().__init__()
        if not 1 <= rank <= min(base.in_features, base.out_features):
            raise ValueError("Invalid LoRA rank")
        self.base = base.requires_grad_(False)
        self.rank = rank
        self.scale = (2*rank if alpha is None else alpha)/rank
        self.A = nn.Parameter(torch.empty(rank, base.in_features, dtype=base.weight.dtype, device=base.weight.device))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, dtype=base.weight.dtype, device=base.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + self.scale * F.linear(F.linear(x, self.A), self.B)

    def merged(self):
        """Materialize the equivalent dense inference layer without modifying base."""
        base = self.base
        output = nn.Linear(base.in_features, base.out_features, bias=base.bias is not None,
                           device=base.weight.device, dtype=base.weight.dtype)
        with torch.no_grad():
            output.weight.copy_(base.weight + self.scale*(self.B @ self.A))
            if base.bias is not None:
                output.bias.copy_(base.bias)
        return output


class TaskTokenEmbedding(nn.Module):
    """Train only additive offsets for reserved task-token embedding rows."""
    def __init__(self, base: nn.Embedding, ids: list[int]):
        super().__init__()
        self.base = base.requires_grad_(False)
        lookup = torch.full((base.num_embeddings,), -1, dtype=torch.long, device=base.weight.device)
        lookup[ids] = torch.arange(len(ids), device=lookup.device)
        self.register_buffer("lookup", lookup)
        self.delta = nn.Parameter(torch.zeros(len(ids), base.embedding_dim, device=base.weight.device, dtype=base.weight.dtype))

    def forward(self, tokens):
        index = self.lookup[tokens]
        return self.base(tokens) + self.delta[index.clamp_min(0)] * (index >= 0).unsqueeze(-1)


class TaskTokenHead(nn.Module):
    """Direct trainable output-row residuals for task tokens and EOS."""
    def __init__(self, base: LoRALinear, ids: list[int]):
        super().__init__()
        self.base = base
        self.register_buffer("ids", torch.tensor(ids, dtype=torch.long, device=base.A.device))
        self.delta = nn.Parameter(torch.zeros(len(ids), base.base.in_features, device=base.A.device, dtype=base.A.dtype))

    def forward(self, x):
        return self.base(x).index_add(-1, self.ids, F.linear(x, self.delta))


def apply_lora(model: Decoder, rank: int, task_token_ids: list[int] | None = None) -> Decoder:
    """Adapt attention, feed-forward projections and untied output head.

    The output head is included because the downstream label tokens were reserved
    at tokenizer fit time but are not positive targets during pretraining.
    """
    if any(isinstance(m, LoRALinear) for m in model.modules()):
        raise ValueError("Model already adapted")
    model.requires_grad_(False)
    def replace(parent):
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear):
                setattr(parent, name, LoRALinear(child, rank))
            else:
                replace(child)
    replace(model)
    if task_token_ids:
        ids = sorted(set(task_token_ids))
        model.token = TaskTokenEmbedding(model.token, ids)
        model.head = TaskTokenHead(model.head, ids)
        model.task_token_ids = ids
    return model


def count_parameters(model):
    return sum(p.numel() for p in model.parameters()), sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(path, model, rank=0):
    torch.save({"config":asdict(model.config), "rank":rank, "task_token_ids":getattr(model,"task_token_ids",None), "state":model.state_dict()}, path)


def load_checkpoint(path, device="cpu"):
    payload = torch.load(path, map_location=device, weights_only=True)
    model = Decoder(ModelConfig(**payload["config"]))
    if payload["rank"]:
        apply_lora(model, payload["rank"], payload.get("task_token_ids"))
    model.load_state_dict(payload["state"])
    return model.to(device)
