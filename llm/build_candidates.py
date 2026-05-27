import argparse
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import tqdm

from common import (
    LABEL_COL,
    OBJECT_COL,
    SUBJECT_COL,
    label_doc,
    read_json,
    read_labels,
    read_relation_csv,
    resolve_path,
    row_text,
    write_jsonl,
)


def top_indices(scores: np.ndarray, k: int) -> List[int]:
    if len(scores) <= k:
        return list(np.argsort(scores)[::-1])
    idx = np.argpartition(scores, -k)[-k:]
    return list(idx[np.argsort(scores[idx])[::-1]])


def lexical_candidates(
    df: pd.DataFrame,
    labels: Sequence[str],
    example_bank: Dict,
    top_k: int,
) -> List[List[Dict]]:
    examples_by_label = example_bank["examples"]
    docs = [label_doc(label, examples_by_label.get(label, [])) for label in labels]
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        lowercase=True,
        min_df=1,
        norm="l2",
    )
    label_matrix = vectorizer.fit_transform(docs)
    query_texts = [
        row_text(str(row[SUBJECT_COL]), str(row[OBJECT_COL]))
        for _, row in df.iterrows()
    ]
    query_matrix = vectorizer.transform(query_texts)
    scores_matrix = query_matrix @ label_matrix.T

    results: List[List[Dict]] = []
    for row_idx in range(scores_matrix.shape[0]):
        scores = np.asarray(scores_matrix[row_idx].todense()).ravel()
        candidates = []
        for label_idx in top_indices(scores, top_k):
            candidates.append(
                {
                    "label": labels[label_idx],
                    "score": float(scores[label_idx]),
                    "source": "lexical",
                }
            )
        results.append(candidates)
    return results


def load_deberta_topk(
    df: pd.DataFrame,
    labels: Sequence[str],
    model_path: Path,
    shortcut_name: str,
    top_k: int,
    batch_size: int,
    max_length: int,
    device_arg: str,
) -> Optional[List[List[Dict]]]:
    if not model_path.exists():
        print(f"DeBERTa checkpoint not found, skip topK: {model_path}")
        return None

    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    def resolve_model_path(model_name: str) -> str:
        path = Path(os.path.expanduser(model_name))
        if path.is_dir():
            return str(path.resolve())
        abs_path = (Path.cwd() / path).resolve()
        if abs_path.is_dir():
            return str(abs_path)
        return model_name

    def load_pretrained_encoder(model_name: str):
        path = resolve_model_path(model_name)
        config = AutoConfig.from_pretrained(path if os.path.isdir(path) else model_name)
        weights_path = Path(path) / "pytorch_model.bin" if os.path.isdir(path) else None
        if weights_path and weights_path.is_file():
            encoder = AutoModel.from_config(config)
            state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
            prefix = "deberta."
            encoder_sd = {
                key[len(prefix):]: value
                for key, value in state_dict.items()
                if key.startswith(prefix)
            }
            encoder_sd.pop("embeddings.position_embeddings.weight", None)
            encoder.load_state_dict(encoder_sd, strict=False)
            return encoder
        return AutoModel.from_pretrained(path if os.path.isdir(path) else model_name)

    class PairDataset(Dataset):
        def __init__(self, data: pd.DataFrame, tokenizer):
            self.data = data.reset_index(drop=True)
            self.tokenizer = tokenizer

        def __len__(self):
            return len(self.data)

        def __getitem__(self, index):
            row = self.data.iloc[index]
            encoded = self.tokenizer(
                str(row[SUBJECT_COL]),
                str(row[OBJECT_COL]),
                max_length=max_length,
                padding="max_length",
                truncation=True,
                return_attention_mask=True,
            )
            return {
                "input_ids": torch.tensor(encoded["input_ids"], dtype=torch.long),
                "attention_mask": torch.tensor(encoded["attention_mask"], dtype=torch.long),
            }

    class CPAModel(nn.Module):
        def __init__(self, model_name: str, num_labels: int):
            super().__init__()
            self.encoder = load_pretrained_encoder(model_name)
            hidden_size = getattr(self.encoder.config, "hidden_size", None)
            if hidden_size is None:
                raise ValueError("Unable to infer hidden_size.")
            self.dropout = nn.Dropout(0.1)
            self.classifier = nn.Linear(hidden_size, num_labels)

        def forward(self, input_ids, attention_mask):
            outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            sequence_output = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]
            cls_embedding = sequence_output[:, 0, :]
            return self.classifier(self.dropout(cls_embedding))

    requested = (device_arg or "gpu").lower().replace("gpu", "cuda", 1)
    device = torch.device(requested if requested.startswith("cuda") and torch.cuda.is_available() else "cpu")
    model_name = resolve_model_path(shortcut_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
    model = CPAModel(model_name, len(labels)).to(device)
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    loader = DataLoader(
        PairDataset(df, tokenizer),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    all_candidates: List[List[Dict]] = []
    with torch.no_grad():
        for batch in tqdm(loader, desc="DeBERTa topK"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
                probs = torch.softmax(model(input_ids, attention_mask), dim=-1)
            values, indices = torch.topk(probs, k=min(top_k, len(labels)), dim=-1)
            for row_values, row_indices in zip(values.cpu().tolist(), indices.cpu().tolist()):
                all_candidates.append(
                    [
                        {
                            "label": labels[label_idx],
                            "score": float(score),
                            "source": "deberta",
                        }
                        for score, label_idx in zip(row_values, row_indices)
                    ]
                )
    return all_candidates


def merge_candidates(
    labels: Sequence[str],
    lexical_rows: Sequence[Sequence[Dict]],
    deberta_rows: Optional[Sequence[Sequence[Dict]]],
    final_top_k: int,
) -> List[List[Dict]]:
    label_rank = {label: idx for idx, label in enumerate(labels)}
    merged_rows: List[List[Dict]] = []
    for row_idx, lexical in enumerate(lexical_rows):
        merged: Dict[str, Dict] = {}
        for cand in lexical:
            label = cand["label"]
            merged.setdefault(label, {"label": label, "score": 0.0, "sources": []})
            merged[label]["score"] += 0.25 * float(cand["score"])
            merged[label]["sources"].append(cand)
        if deberta_rows is not None:
            for cand in deberta_rows[row_idx]:
                label = cand["label"]
                merged.setdefault(label, {"label": label, "score": 0.0, "sources": []})
                # DeBERTa is already trained on this task, so make it the primary rank signal.
                merged[label]["score"] += 1.0 + math.log1p(float(cand["score"]))
                merged[label]["sources"].append(cand)

        row_candidates = sorted(
            merged.values(),
            key=lambda item: (-item["score"], label_rank.get(item["label"], 10**9)),
        )
        merged_rows.append(row_candidates[:final_top_k])
    return merged_rows


def build_candidates(args: argparse.Namespace) -> None:
    input_csv = resolve_path(args.input_csv)
    labels_path = resolve_path(args.labels_path)
    example_bank_path = resolve_path(args.example_bank)
    output_file = resolve_path(args.output_file)

    labels = read_labels(labels_path)
    df = read_relation_csv(input_csv)
    if args.limit:
        df = df.head(args.limit).copy()

    example_bank = read_json(example_bank_path)
    lexical_rows = lexical_candidates(df, labels, example_bank, args.lexical_top_k)

    deberta_rows = None
    if args.deberta_model_path:
        deberta_rows = load_deberta_topk(
            df,
            labels,
            resolve_path(args.deberta_model_path),
            args.deberta_shortcut_name,
            args.deberta_top_k,
            args.deberta_batch_size,
            args.max_length,
            args.device,
        )

    merged_rows = merge_candidates(labels, lexical_rows, deberta_rows, args.final_top_k)
    records = []
    has_gold = LABEL_COL in df.columns
    for row_idx, (_, row) in enumerate(df.iterrows()):
        record = {
            "row_id": int(row_idx),
            SUBJECT_COL: str(row[SUBJECT_COL]),
            OBJECT_COL: str(row[OBJECT_COL]),
            "candidates": merged_rows[row_idx],
        }
        if has_gold and pd.notna(row.get(LABEL_COL)):
            record["gold_label"] = str(row[LABEL_COL])
        records.append(record)

    write_jsonl(output_file, records)
    top1_gold = None
    if has_gold:
        correct = sum(
            1 for row in records
            if row.get("gold_label") and row["candidates"] and row["candidates"][0]["label"] == row["gold_label"]
        )
        top1_gold = correct / len(records) if records else 0.0
    print(f"Wrote {len(records)} candidate rows to {output_file}.")
    if top1_gold is not None:
        print(f"Candidate top1 accuracy on labeled data: {top1_gold:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build topK relation candidates for LLM reranking.")
    parser.add_argument("--input_csv", default="dataset/test.csv")
    parser.add_argument("--labels_path", default="dataset/labels.txt")
    parser.add_argument("--example_bank", default="llm_cache/example_bank.json")
    parser.add_argument("--output_file", default="llm_cache/test_candidates.jsonl")
    parser.add_argument("--lexical_top_k", type=int, default=40)
    parser.add_argument("--final_top_k", type=int, default=30)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--deberta_model_path", default="")
    parser.add_argument("--deberta_shortcut_name", default="../deberta-v3-large")
    parser.add_argument("--deberta_top_k", type=int, default=30)
    parser.add_argument("--deberta_batch_size", type=int, default=64)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--device", default="gpu")
    return parser.parse_args()


if __name__ == "__main__":
    build_candidates(parse_args())
