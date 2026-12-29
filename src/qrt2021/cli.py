"""Command line: ``qrt2021 cv`` and ``qrt2021 predict``."""

from __future__ import annotations

import argparse
from pathlib import Path

from .baseline import cross_val_predict_baseline
from .data import Dataset, load_dataset
from .metrics import weighted_accuracy
from .model import ModelConfig, PeriodAwareElasticNet
from .similarity import dataset_similarity
from .validation import assign_folds, select_alpha


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="qrt2021", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", type=Path, default=Path("data"), help="folder with the challenge files")
    common.add_argument("--alphas", type=float, nargs="+", default=[0.05, 0.08, 0.12],
                        help="penalty strengths to try")
    common.add_argument("--folds", type=int, default=5)
    common.add_argument("--seed", type=int, default=1, help="seed for the folds")

    cv = commands.add_parser("cv", parents=[common], help="cross-validate the model")
    cv.add_argument("--baseline", action="store_true", help="also score the top-correlates baseline")

    predict = commands.add_parser("predict", parents=[common], help="write a submission file")
    predict.add_argument("--output", type=Path, default=Path("submission.csv"))
    predict.add_argument("--force", action="store_true", help="overwrite an existing output file")
    return parser


def write_submission(data: Dataset, S_test, alpha: float, output: Path) -> None:
    model = PeriodAwareElasticNet(data.group_weights, ModelConfig(alpha=alpha))
    model.fit(data.F_train, data.R_train)
    submission = data.submission(model.predict(data.F_test, S_test))
    submission.to_csv(output)
    print(f"Wrote {len(submission)} predictions to {output}")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "predict" and args.output.exists() and not args.force:
        parser.error(f"{args.output} already exists (use --force to overwrite)")

    print(f"Loading {args.data} ...")
    data = load_dataset(args.data)
    S_train, S_test = dataset_similarity(data)

    if args.command == "cv" and args.baseline:
        fold = assign_folds(len(data.F_train), args.folds, args.seed)
        pred = cross_val_predict_baseline(data.F_train, data.R_train, fold)
        print(f"Baseline (top 14 correlates): {weighted_accuracy(data.R_train, pred):.4f}")

    # A single penalty needs no cross-validation before predicting.
    if args.command == "cv" or len(args.alphas) > 1:
        alpha, scores = select_alpha(data, S_train, args.alphas, n_folds=args.folds, seed=args.seed)
        print(scores.round(4).to_string())
        print(f"Best alpha: {alpha}")
    else:
        alpha = args.alphas[0]

    if args.command == "predict":
        write_submission(data, S_test, alpha, args.output)
    return 0
