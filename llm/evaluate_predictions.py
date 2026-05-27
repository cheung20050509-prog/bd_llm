import argparse
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from common import (
    LABEL_COL,
    read_jsonl,
    read_labels,
    read_relation_csv,
    resolve_path,
    validate_submission_frame,
)


def evaluate_labels(gold: List[str], pred: List[str]) -> Dict[str, float]:
    if len(gold) != len(pred):
        raise ValueError(f"Gold/pred length mismatch: {len(gold)} vs {len(pred)}")
    total = len(gold)
    correct = sum(g == p for g, p in zip(gold, pred))

    by_label_total = Counter(gold)
    by_label_correct = Counter(g for g, p in zip(gold, pred) if g == p)
    per_label_acc = [
        by_label_correct[label] / count
        for label, count in by_label_total.items()
    ]
    return {
        "accuracy": correct / max(total, 1),
        "macro_label_accuracy": sum(per_label_acc) / max(len(per_label_acc), 1),
        "correct": correct,
        "total": total,
        "label_count": len(by_label_total),
    }


def evaluate_submission(gold_csv: Path, submission_csv: Path, labels_path: Path) -> None:
    labels = read_labels(labels_path)
    gold_df = read_relation_csv(gold_csv)
    sub_df = pd.read_csv(submission_csv, low_memory=False, encoding="utf-8-sig")
    ok, errors = validate_submission_frame(sub_df, labels, len(gold_df))
    if not ok:
        raise ValueError("; ".join(errors))
    metrics = evaluate_labels(
        gold_df[LABEL_COL].astype(str).tolist(),
        sub_df[LABEL_COL].astype(str).tolist(),
    )
    print_metrics("submission", metrics)


def evaluate_candidates(gold_csv: Path, candidate_file: Path, top_ks: List[int]) -> None:
    gold_df = read_relation_csv(gold_csv)
    gold = gold_df[LABEL_COL].astype(str).tolist()
    rows = list(read_jsonl(candidate_file))
    if len(rows) != len(gold):
        raise ValueError(f"Candidate/gold length mismatch: {len(rows)} vs {len(gold)}")

    for k in top_ks:
        hit = 0
        pred = []
        for idx, row in enumerate(rows):
            labels = [cand["label"] for cand in row["candidates"][:k]]
            if gold[idx] in labels:
                hit += 1
            pred.append(labels[0] if labels else "")
        print(f"candidate top{k} recall: {hit / max(len(gold), 1):.4f} ({hit}/{len(gold)})")
        if k == 1:
            print_metrics("candidate top1", evaluate_labels(gold, pred))


def print_metrics(name: str, metrics: Dict[str, float]) -> None:
    print(
        f"{name}: acc={metrics['accuracy']:.4f}, "
        f"macro_label_acc={metrics['macro_label_accuracy']:.4f}, "
        f"correct={int(metrics['correct'])}/{int(metrics['total'])}, "
        f"labels={int(metrics['label_count'])}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate submissions or candidate topK on labeled data.")
    parser.add_argument("--gold_csv", default="llm_cache/eval_sample.csv")
    parser.add_argument("--labels_path", default="dataset/labels.txt")
    parser.add_argument("--submission_csv", default="")
    parser.add_argument("--candidate_file", default="")
    parser.add_argument("--top_ks", default="1,5,10,20,30")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    gold_csv = resolve_path(args.gold_csv)
    labels_path = resolve_path(args.labels_path)
    if args.submission_csv:
        evaluate_submission(gold_csv, resolve_path(args.submission_csv), labels_path)
    if args.candidate_file:
        top_ks = [int(item) for item in args.top_ks.split(",") if item.strip()]
        evaluate_candidates(gold_csv, resolve_path(args.candidate_file), top_ks)
