"""Command line.

    python -m appliedml train all
    python -m appliedml train spam
    python -m appliedml predict spam "WINNER!! Claim your prize now"
    python -m appliedml serve flask
    python -m appliedml serve fastapi
"""

from __future__ import annotations

import argparse
import json
import sys

MODELS = ("spam", "carprice", "housing")


def _train(names: list[str]) -> int:
    from .common import format_metrics

    failures = 0
    for name in names:
        print(f"\n{'=' * 68}\n{name}\n{'=' * 68}")
        try:
            if name == "spam":
                from .spam import train
            elif name == "carprice":
                from .carprice import train
            else:
                from .housing import train

            card = train()
            print()
            print(format_metrics(card))
        except Exception as error:  # noqa: BLE001
            print(f"  FAILED: {type(error).__name__}: {error}", file=sys.stderr)
            failures += 1

    return 1 if failures else 0


def _predict(name: str, inputs: list[str]) -> int:
    if name == "spam":
        from .spam import predict

        print(json.dumps(predict(inputs), indent=2))
        return 0

    # The regressors need structured records, which are impractical as positional
    # arguments — accept JSON instead, from an argument or stdin.
    raw = inputs[0] if inputs else sys.stdin.read()
    try:
        records = json.loads(raw)
    except json.JSONDecodeError as error:
        print(f"expected a JSON object or array: {error}", file=sys.stderr)
        return 1

    if isinstance(records, dict):
        records = [records]

    if name == "carprice":
        from .carprice import predict as predict_car

        print(json.dumps(predict_car(records), indent=2))
    else:
        from .housing import predict as predict_housing

        print(json.dumps(predict_housing(records), indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="appliedml",
        description="Train, inspect and serve three applied ML models.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="train one model or all of them")
    train.add_argument("name", choices=[*MODELS, "all"])

    predict = sub.add_parser("predict", help="predict with a trained model")
    predict.add_argument("name", choices=MODELS)
    predict.add_argument(
        "inputs",
        nargs="*",
        help="messages for spam; a JSON record or array for the regressors",
    )

    card = sub.add_parser("card", help="print a model card")
    card.add_argument("name", choices=MODELS)

    serve = sub.add_parser("serve", help="run a development server")
    serve.add_argument("framework", choices=("flask", "fastapi"))

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "train":
        return _train(list(MODELS) if args.name == "all" else [args.name])

    if args.command == "predict":
        return _predict(args.name, args.inputs)

    if args.command == "card":
        from .common import load_model

        _, card = load_model(args.name)
        print(json.dumps(card, indent=2))
        return 0

    if args.command == "serve":
        if args.framework == "flask":
            from .serving.flask_app import main as run

            print("Car price API on http://127.0.0.1:5000  (/health, /model, /predict)")
        else:
            from .serving.fastapi_app import main as run

            print("Housing + spam API on http://127.0.0.1:8000  (/docs for OpenAPI)")
        run()
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
