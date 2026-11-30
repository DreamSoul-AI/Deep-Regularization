"""Command-line entry points; no implicit experiment expansion or retries."""
import argparse
import json
from pathlib import Path

from .config import load_config
from .runner import report_run, run_job


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run one explicitly configured deep regularization job")
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate", help="Validate/expand configuration without training")
    validate.add_argument("config", type=Path)
    run = commands.add_parser("run", help="Run or explicitly resume one declared job")
    run.add_argument("config", type=Path)
    run.add_argument("--resume", choices=["latest", "previous", "initial", "final"])
    run.add_argument("--stop-after", type=int, help="Controlled pause at this completed epoch")
    report = commands.add_parser("report", help="Verify saved final state and regenerate report")
    report.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    if args.command == "validate":
        result = load_config(args.config).to_dict()
    elif args.command == "run":
        result = run_job(args.config, resume=args.resume, stop_after=args.stop_after)
    else:
        result = report_run(args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
