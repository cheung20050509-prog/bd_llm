import argparse
from pathlib import Path

from common import (
    LABEL_COL,
    group_examples_by_label,
    load_train_examples,
    read_labels,
    resolve_path,
    sample_examples,
    write_json,
)


def build_example_bank(args: argparse.Namespace) -> None:
    train_dir = resolve_path(args.train_dir)
    labels_path = resolve_path(args.labels_path)
    output_file = resolve_path(args.output_file)

    labels = read_labels(labels_path)
    examples = load_train_examples(train_dir)
    grouped = group_examples_by_label(examples)
    bank = sample_examples(examples, args.max_per_label, args.seed)

    missing_labels = [label for label in labels if label not in bank]
    if missing_labels:
        raise ValueError(f"{len(missing_labels)} labels have no training examples: {missing_labels[:10]}")

    payload = {
        "meta": {
            "train_dir": str(train_dir),
            "labels_path": str(labels_path),
            "label_count": len(labels),
            "example_count": len(examples),
            "max_per_label": args.max_per_label,
            "seed": args.seed,
        },
        "label_counts": {label: len(grouped.get(label, [])) for label in labels},
        "examples": {label: bank.get(label, []) for label in labels},
    }
    write_json(output_file, payload)

    min_count = min(payload["label_counts"].values())
    max_count = max(payload["label_counts"].values())
    print(f"Loaded {len(examples)} training rows across {len(labels)} labels.")
    print(f"Per-label raw count range: {min_count} - {max_count}.")
    print(f"Saved example bank to {output_file}.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a few-shot example bank for local LLM prompts.")
    parser.add_argument("--train_dir", default="dataset/Train_Set")
    parser.add_argument("--labels_path", default="dataset/labels.txt")
    parser.add_argument("--output_file", default="llm_cache/example_bank.json")
    parser.add_argument("--max_per_label", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    build_example_bank(parse_args())
