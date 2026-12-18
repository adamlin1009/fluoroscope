"""Run the matched reviewer pilot one stage at a time."""

import argparse
from pathlib import Path

from .run import DEFAULT_MODEL, Study, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in [
        ("prepare", "Write notebook-compatible data and a frozen study plan"),
        ("baseline", "Score only the base model on author development tables"),
        ("train", "Train both adapters for each planned seed"),
        ("evaluate", "Score every checkpoint on both voices"),
        ("analyze", "Verify the full grid and export paired statistics and figures"),
    ]:
        stage = commands.add_parser(name, help=help_text)
        stage.add_argument("run", type=Path, help="Study directory under artifacts/")
        if name == "prepare":
            stage.add_argument("--model", default=DEFAULT_MODEL)
            stage.add_argument("--revision", help="Resolve a Hub branch, tag or commit")
            stage.add_argument(
                "--device", choices=["cpu", "cuda", "mps"], default="cpu"
            )
            stage.add_argument("--seeds", type=int, nargs="+")
            stage.add_argument(
                "--difficulty-pilot",
                action="store_true",
                help="One seed, development only, with and without printed means",
            )
            stage.add_argument("--data-seed", type=int, default=1701)
            stage.add_argument(
                "--batch-size", type=int, default=8, help="Evaluation batch size"
            )
            stage.add_argument(
                "--micro-batch", type=int, default=2, help="Training micro-batch size"
            )
        if name in ("evaluate", "analyze"):
            stage.add_argument("--split", choices=["dev", "test"], default="dev")
        if name in ("baseline", "analyze"):
            stage.add_argument("--figures", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(
            args.run,
            **{k: v for k, v in vars(args).items() if k not in ("run", "command")},
        )
        print(args.run / "plan.json")
        return
    study = Study(args.run)
    if args.command == "train":
        study.train()
    elif args.command == "evaluate":
        study.evaluate(args.split)
    else:
        from .analysis import analyze

        baseline = args.command == "baseline"
        if baseline:
            study.evaluate(baseline=True)
        analyze(
            study,
            "dev" if baseline else args.split,
            args.figures or Path("figures/reviewer") / args.run.name,
            baseline=baseline,
        )


if __name__ == "__main__":
    main()
