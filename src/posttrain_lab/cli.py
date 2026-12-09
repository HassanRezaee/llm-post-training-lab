"""Command line interface."""
import argparse
import json
from pathlib import Path
from .data import load_data,sha256


def main():
    parser=argparse.ArgumentParser(prog="posttrain")
    sub=parser.add_subparsers(dest="command",required=True)
    verify=sub.add_parser("verify",help="Verify dataset hashes and splits")
    verify.add_argument("--data",type=Path,default=Path("data"))
    run=sub.add_parser("run",help="Train, evaluate and write a report")
    run.add_argument("--data",type=Path,default=Path("data")); run.add_argument("--config",type=Path,default=Path("configs/reference.json"))
    run.add_argument("--out",type=Path,required=True); run.add_argument("--base-run",type=Path); run.add_argument("--device",default="cpu",choices=["cpu","cuda","mps"])
    report=sub.add_parser("report",help="Regenerate plots from saved logs and predictions")
    report.add_argument("--out",type=Path,required=True); report.add_argument("--extra",type=Path)
    args=parser.parse_args()
    if args.command=="verify":
        provenance=json.loads((args.data/"provenance.json").read_text())
        for name,digest in provenance["sha256"].items():
            if sha256(args.data/name)!=digest:
                raise SystemExit(f"Dataset checksum mismatch: {name}")
        split,corpus=load_data(args.data);print("Verified dataset hashes and disjoint groups:", {k:len(v) for k,v in split.items()})
    elif args.command=="run":
        from .runner import run
        from .report import render
        run(args.data,json.loads(args.config.read_text()),args.out,args.device,args.base_run);render(args.out)
    elif args.command=="report":
        from .report import render
        render(args.out,args.extra)
