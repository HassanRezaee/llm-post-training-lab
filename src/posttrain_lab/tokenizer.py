"""SentencePiece tokenizer fitted only on pretraining-train documents."""
from __future__ import annotations

from pathlib import Path
import tempfile

import sentencepiece as spm

from .data import LABELS

SPECIALS = ["<task>", "<answer>"] + [f"<label_{label}>" for label in LABELS]


class Tokenizer:
    def __init__(self, path: Path):
        self.sp = spm.SentencePieceProcessor(model_file=str(path))
        self.pad = self.sp.pad_id()
        self.bos = self.sp.bos_id()
        self.eos = self.sp.eos_id()
        self.task = self.sp.piece_to_id("<task>")
        self.answer = self.sp.piece_to_id("<answer>")
        self.label_ids = {label: self.sp.piece_to_id(f"<label_{label}>") for label in LABELS}
        if len(set(self.label_ids.values())) != len(LABELS) or self.sp.unk_id() in self.label_ids.values():
            raise ValueError("Tokenizer must reserve all label tokens")

    @property
    def size(self) -> int:
        return self.sp.get_piece_size()

    def encode(self, text: str) -> list[int]:
        # Prevent literal special control tokens from entering the input text.
        for token in SPECIALS + ["<s>", "</s>", "<pad>", "<unk>"]:
            text = text.replace(token, token.replace("<", "[").replace(">", "]"))
        return self.sp.encode(text, out_type=int)

    def prompt(self, text: str, context: int) -> list[int]:
        # Leave one input position for the answer token and one for the next EOS target.
        if context < 8:
            raise ValueError("context too small")
        return [self.bos, self.task] + self.encode(text)[:context-4] + [self.answer]


def fit_tokenizer(rows: list[dict], model_path: Path, vocab_size: int) -> Tokenizer:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        corpus = Path(td) / "corpus.txt"
        corpus.write_text("\n".join(r["text"].replace("\n", " ") for r in rows), encoding="utf-8")
        prefix = Path(td) / "tokenizer"
        spm.SentencePieceTrainer.train(input=str(corpus), model_prefix=str(prefix),
            model_type="bpe", vocab_size=vocab_size, character_coverage=1.0,
            pad_id=0, unk_id=1, bos_id=2, eos_id=3, user_defined_symbols=SPECIALS,
            shuffle_input_sentence=False, num_threads=1, max_sentence_length=50000,
            hard_vocab_limit=False, minloglevel=2)
        model_path.write_bytes(prefix.with_suffix(".model").read_bytes())
    return Tokenizer(model_path)
