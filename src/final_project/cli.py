from __future__ import annotations

import argparse
from pathlib import Path

from final_project.experiment import run_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CS 439 final project CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    run_cmd = sub.add_parser("run", help="Run the current experiment pipeline")
    run_cmd.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Directory for generated outputs",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "run":
        outputs = run_experiment(args.results_dir)
        print("Generated outputs:")
        for name, df in outputs.items():
            print(f"- {name}: {len(df)} rows")


if __name__ == "__main__":
    main()
