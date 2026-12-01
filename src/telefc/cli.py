"""``telefc fetch | evaluate | report``."""

from __future__ import annotations

import argparse
from pathlib import Path


def build_models(names: list[str], finetune_steps: int):
    from . import models as m

    table = {
        "naive": lambda: m.Naive(),
        "mean": lambda: m.MovingMean(),
        "ridge": lambda: m.RidgeAR(),
        "ets": lambda: m.ETS(),
        "bolt": lambda: m.ChronosBolt(),
        "c2": lambda: m.Chronos2(),
        "c2cov": lambda: m.Chronos2(covariates=True),
        "c2ft": lambda: m.Chronos2(finetune_steps=finetune_steps),
    }
    return [table[n]() for n in names]


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="telefc")
    p.add_argument("--data", default="data/telecomts", help="root of the TelecomTS raw files")
    p.add_argument("--out", default="reports/results")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch")
    pe = sub.add_parser("evaluate")
    pe.add_argument("--resolution", choices=["100ms", "1s"], required=True)
    pe.add_argument("--models", default="naive,mean,ridge,bolt,c2,c2cov")
    pe.add_argument("--max-per-rec", type=int, default=60)
    pe.add_argument("--finetune-steps", type=int, default=300)
    pu = sub.add_parser("reproduce-upstream")
    pu.add_argument("--upstream", default="data/upstream/TelecomTS")
    pu.add_argument("--chunks", default="data/upstream/chunks")
    pu.add_argument("--epochs", type=int, default=5)
    pu.add_argument("--max-train-windows", type=int, default=60_000)
    sub.add_parser("report")
    args = p.parse_args(argv)

    if args.cmd == "fetch":
        from .data import fetch

        fetch(Path(args.data))
    elif args.cmd == "evaluate":
        from .evaluate import run

        run(Path(args.data), args.resolution,
            build_models(args.models.split(","), args.finetune_steps), Path(args.out),
            args.max_per_rec)
    elif args.cmd == "reproduce-upstream":
        import json

        from .upstream import run as reproduce

        r = reproduce(Path(args.upstream), Path(args.chunks), Path(args.out), args.epochs,
                      max_train_windows=args.max_train_windows)
        print(json.dumps(r, indent=2))
    elif args.cmd == "report":
        from .report import write

        write(Path(args.out))


if __name__ == "__main__":
    main()
