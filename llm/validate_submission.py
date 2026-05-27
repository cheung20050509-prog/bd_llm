import argparse

import pandas as pd

from common import read_labels, read_relation_csv, resolve_path, validate_submission_frame


def validate(args: argparse.Namespace) -> None:
    input_csv = resolve_path(args.input_csv)
    submission_csv = resolve_path(args.submission_csv)
    labels_path = resolve_path(args.labels_path)

    expected_rows = len(read_relation_csv(input_csv))
    labels = read_labels(labels_path)
    submission = pd.read_csv(submission_csv, low_memory=False, encoding="utf-8-sig")
    ok, errors = validate_submission_frame(submission, labels, expected_rows)
    if not ok:
        raise SystemExit("Invalid submission:\n- " + "\n- ".join(errors))
    print(f"Valid submission: {submission_csv} ({expected_rows} rows)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate a competition submission CSV.")
    parser.add_argument("--input_csv", default="dataset/test.csv")
    parser.add_argument("--labels_path", default="dataset/labels.txt")
    parser.add_argument("--submission_csv", default="../contest/submission_llm.csv")
    return parser.parse_args()


if __name__ == "__main__":
    validate(parse_args())
