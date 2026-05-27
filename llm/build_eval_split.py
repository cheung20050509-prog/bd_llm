import argparse
import random
from collections import defaultdict
from typing import Dict, List

import pandas as pd

from common import LABEL_COL, OBJECT_COL, SUBJECT_COL, load_train_examples, resolve_path


def build_eval_split(args: argparse.Namespace) -> None:
    train_dir = resolve_path(args.train_dir)
    output_file = resolve_path(args.output_file)
    rng = random.Random(args.seed)

    grouped: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in load_train_examples(train_dir):
        grouped[row[LABEL_COL]].append(row)

    sampled = []
    for label, rows in sorted(grouped.items()):
        k = min(args.per_label, len(rows))
        sampled.extend(rng.sample(rows, k))

    if args.max_rows and len(sampled) > args.max_rows:
        sampled = rng.sample(sampled, args.max_rows)

    rng.shuffle(sampled)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(sampled, columns=[SUBJECT_COL, OBJECT_COL, LABEL_COL]).to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig",
    )
    print(f"Saved {len(sampled)} labeled eval rows to {output_file}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a fixed labeled eval CSV from Train_Set.")
    parser.add_argument("--train_dir", default="dataset/Train_Set")
    parser.add_argument("--output_file", default="llm_cache/eval_sample.csv")
    parser.add_argument("--per_label", type=int, default=2)
    parser.add_argument("--max_rows", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


if __name__ == "__main__":
    build_eval_split(parse_args())
