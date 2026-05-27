import csv
import json
import os
import random
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd


SUBJECT_COL = "Subject"
OBJECT_COL = "Object"
LABEL_COL = "Label"


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def resolve_path(path: str, base: Optional[Path] = None) -> Path:
    expanded = Path(os.path.expanduser(path))
    if expanded.is_absolute():
        return expanded
    return (base or repo_root()).joinpath(expanded).resolve()


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(col).strip() for col in df.columns]
    return df


def find_column(df: pd.DataFrame, expected: str) -> str:
    expected_lower = expected.lower()
    for col in df.columns:
        if str(col).strip().lower() == expected_lower:
            return col
    raise ValueError(f"CSV must contain a {expected!r} column.")


def read_labels(labels_path: Path) -> List[str]:
    with labels_path.open("r", encoding="utf-8-sig") as f:
        labels = [line.strip() for line in f if line.strip()]
    if not labels:
        raise ValueError(f"No labels found in {labels_path}")
    return labels


def read_relation_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False, encoding="utf-8-sig")
    df = normalize_columns(df)
    subject_col = find_column(df, SUBJECT_COL)
    object_col = find_column(df, OBJECT_COL)
    rename = {subject_col: SUBJECT_COL, object_col: OBJECT_COL}
    if LABEL_COL in df.columns:
        rename[LABEL_COL] = LABEL_COL
    return df.rename(columns=rename)


def iter_train_examples(train_dir: Path) -> Iterable[Dict[str, str]]:
    if not train_dir.is_dir():
        raise FileNotFoundError(f"Train directory not found: {train_dir}")

    for csv_path in sorted(train_dir.glob("*.csv")):
        label = csv_path.stem
        df = read_relation_csv(csv_path)
        valid_df = df[[SUBJECT_COL, OBJECT_COL]].dropna()
        for _, row in valid_df.iterrows():
            yield {
                SUBJECT_COL: str(row[SUBJECT_COL]),
                OBJECT_COL: str(row[OBJECT_COL]),
                LABEL_COL: label,
            }


def load_train_examples(train_dir: Path) -> List[Dict[str, str]]:
    return list(iter_train_examples(train_dir))


def group_examples_by_label(examples: Sequence[Dict[str, str]]) -> Dict[str, List[Dict[str, str]]]:
    grouped: Dict[str, List[Dict[str, str]]] = {}
    for ex in examples:
        grouped.setdefault(ex[LABEL_COL], []).append(ex)
    return grouped


def sample_examples(
    examples: Sequence[Dict[str, str]],
    max_per_label: int,
    seed: int,
) -> Dict[str, List[Dict[str, str]]]:
    rng = random.Random(seed)
    grouped = group_examples_by_label(examples)
    bank: Dict[str, List[Dict[str, str]]] = {}
    for label, rows in sorted(grouped.items()):
        if len(rows) <= max_per_label:
            picked = list(rows)
        else:
            picked = rng.sample(list(rows), max_per_label)
        bank[label] = [
            {
                SUBJECT_COL: row[SUBJECT_COL],
                OBJECT_COL: row[OBJECT_COL],
            }
            for row in picked
        ]
    return bank


def row_text(subject: str, object_: str) -> str:
    return f"Subject: {subject}\nObject: {object_}"


def label_doc(label: str, examples: Sequence[Dict[str, str]]) -> str:
    parts = [label]
    for ex in examples:
        parts.append(str(ex.get(SUBJECT_COL, "")))
        parts.append(str(ex.get(OBJECT_COL, "")))
    return " ".join(parts)


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def read_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path: Path) -> Iterable[Dict]:
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def append_jsonl(path: Path, rows: Iterable[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, rows: Iterable[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def clean_label_text(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json|text)?", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"```$", "", text).strip()
    return text.strip().strip('"').strip("'").strip()


def parse_label_from_text(text: str, candidates: Sequence[str]) -> Optional[str]:
    cleaned = clean_label_text(text)
    candidate_set = set(candidates)
    if cleaned in candidate_set:
        return cleaned

    # JSON-style outputs are common even when asked not to use JSON.
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            for key in ("label", "Label", "answer", "prediction"):
                value = parsed.get(key)
                if isinstance(value, str) and value.strip() in candidate_set:
                    return value.strip()
        elif isinstance(parsed, str) and parsed.strip() in candidate_set:
            return parsed.strip()
    except json.JSONDecodeError:
        pass

    lowered = cleaned.lower()
    exact_lower = {label.lower(): label for label in candidates}
    if lowered in exact_lower:
        return exact_lower[lowered]

    # Prefer longest labels when searching substrings to avoid partial collisions.
    for label in sorted(candidates, key=len, reverse=True):
        if re.search(rf"(?<!\w){re.escape(label)}(?!\w)", cleaned, flags=re.IGNORECASE):
            return label
    return None


def write_submission(input_csv: Path, output_csv: Path, predictions: Dict[int, str]) -> None:
    df = read_relation_csv(input_csv)
    df[LABEL_COL] = None
    for row_idx, label in predictions.items():
        df.loc[int(row_idx), LABEL_COL] = label
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df[[SUBJECT_COL, OBJECT_COL, LABEL_COL]].to_csv(
        output_csv,
        index=False,
        encoding="utf-8-sig",
        quoting=csv.QUOTE_MINIMAL,
    )


def validate_submission_frame(df: pd.DataFrame, labels: Sequence[str], expected_rows: int) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    df = normalize_columns(df)
    required = [SUBJECT_COL, OBJECT_COL, LABEL_COL]
    if list(df.columns[:3]) != required:
        errors.append(f"First three columns must be {required}, got {list(df.columns[:3])}")
    if len(df) != expected_rows:
        errors.append(f"Expected {expected_rows} rows, got {len(df)}")
    missing = df[LABEL_COL].isna().sum() if LABEL_COL in df.columns else expected_rows
    if missing:
        errors.append(f"{missing} rows have empty labels")
    label_set = set(labels)
    if LABEL_COL in df.columns:
        invalid = sorted(set(df[LABEL_COL].dropna().astype(str)) - label_set)
        if invalid:
            errors.append(f"{len(invalid)} invalid labels, examples: {invalid[:10]}")
    return not errors, errors
