import argparse
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

from tqdm import tqdm

from common import (
    LABEL_COL,
    OBJECT_COL,
    SUBJECT_COL,
    append_jsonl,
    parse_label_from_text,
    read_json,
    read_jsonl,
    read_relation_csv,
    resolve_path,
    write_submission,
)


SYSTEM_PROMPT = (
    "You are a relation classification model for table semantic relation extraction. "
    "For each Subject/Object pair, choose exactly one relation label from the candidate list. "
    "Output only the exact label text, with no explanation."
)


def load_candidate_rows(path: Path, limit: int = 0) -> List[Dict]:
    rows = list(read_jsonl(path))
    if limit:
        rows = rows[:limit]
    if not rows:
        raise ValueError(f"No candidate rows found in {path}")
    return rows


def load_cache(path: Path) -> Dict[int, Dict]:
    cached: Dict[int, Dict] = {}
    for row in read_jsonl(path):
        if "row_id" in row and "label" in row:
            cached[int(row["row_id"])] = row
    return cached


def candidate_labels(row: Dict, max_candidates: int) -> List[str]:
    return [cand["label"] for cand in row["candidates"][:max_candidates]]


def build_prompt(
    row: Dict,
    example_bank: Dict,
    max_candidates: int,
    examples_per_candidate: int,
) -> List[Dict[str, str]]:
    labels = candidate_labels(row, max_candidates)
    lines = [
        "Classify the relation between the two table values.",
        "",
        f"Subject: {row[SUBJECT_COL]}",
        f"Object: {row[OBJECT_COL]}",
        "",
        "Candidate labels:",
    ]
    for idx, label in enumerate(labels, start=1):
        lines.append(f"{idx}. {label}")

    examples_by_label = example_bank.get("examples", {})
    if examples_per_candidate > 0:
        lines.extend(["", "Reference examples from training data:"])
        for label in labels:
            examples = examples_by_label.get(label, [])[:examples_per_candidate]
            for ex in examples:
                lines.append(
                    f"- Label: {label} | Subject: {ex.get(SUBJECT_COL, '')} | Object: {ex.get(OBJECT_COL, '')}"
                )

    lines.extend(
        [
            "",
            "Return exactly one candidate label. Do not output JSON. Do not explain.",
            "Answer:",
        ]
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "\n".join(lines)},
    ]


def messages_to_prompt(tokenizer, messages: Sequence[Dict[str, str]]) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                list(messages),
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                list(messages),
                tokenize=False,
                add_generation_prompt=True,
            )
    return "\n\n".join(f"{msg['role'].upper()}:\n{msg['content']}" for msg in messages) + "\nASSISTANT:\n"


def batch_iter(rows: Sequence[Dict], batch_size: int) -> Iterable[List[Dict]]:
    for idx in range(0, len(rows), batch_size):
        yield list(rows[idx:idx + batch_size])


class FallbackGenerator:
    name = "fallback"

    def generate(self, prompts: Sequence[str]) -> List[str]:
        raise RuntimeError("Fallback generator should not receive prompts.")


class VllmGenerator:
    name = "vllm"

    def __init__(self, args: argparse.Namespace):
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        self.tokenizer = AutoTokenizer.from_pretrained(
            args.model_name_or_path,
            trust_remote_code=args.trust_remote_code,
        )
        self.llm = LLM(
            model=args.model_name_or_path,
            tensor_parallel_size=args.tensor_parallel_size,
            dtype=args.dtype,
            trust_remote_code=args.trust_remote_code,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len,
        )
        self.sampling_params = SamplingParams(
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_new_tokens,
            stop=["\n\n", "<|im_end|>"],
        )

    def format_prompt(self, messages: Sequence[Dict[str, str]]) -> str:
        return messages_to_prompt(self.tokenizer, messages)

    def generate(self, prompts: Sequence[str]) -> List[str]:
        outputs = self.llm.generate(list(prompts), self.sampling_params)
        return [output.outputs[0].text.strip() for output in outputs]


class TransformersGenerator:
    name = "transformers"

    def __init__(self, args: argparse.Namespace):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(
            args.model_name_or_path,
            trust_remote_code=args.trust_remote_code,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            args.model_name_or_path,
            torch_dtype="auto",
            device_map="auto",
            trust_remote_code=args.trust_remote_code,
        )
        self.temperature = args.temperature
        self.top_p = args.top_p
        self.max_new_tokens = args.max_new_tokens

    def format_prompt(self, messages: Sequence[Dict[str, str]]) -> str:
        return messages_to_prompt(self.tokenizer, messages)

    def generate(self, prompts: Sequence[str]) -> List[str]:
        inputs = self.tokenizer(list(prompts), return_tensors="pt", padding=True).to(self.model.device)
        with self.torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                do_sample=self.temperature > 0,
                temperature=max(self.temperature, 1e-5),
                top_p=self.top_p,
                max_new_tokens=self.max_new_tokens,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        generated = outputs[:, inputs["input_ids"].shape[1]:]
        return self.tokenizer.batch_decode(generated, skip_special_tokens=True)


def make_generator(args: argparse.Namespace):
    if args.backend == "fallback":
        return FallbackGenerator()
    if args.backend == "vllm":
        return VllmGenerator(args)
    if args.backend == "transformers":
        return TransformersGenerator(args)
    try:
        return VllmGenerator(args)
    except Exception as exc:
        print(f"vLLM unavailable, falling back to transformers: {exc}")
        return TransformersGenerator(args)


def predict(args: argparse.Namespace) -> None:
    input_csv = resolve_path(args.input_csv)
    candidate_file = resolve_path(args.candidate_file)
    example_bank_file = resolve_path(args.example_bank)
    cache_file = resolve_path(args.cache_file)
    output_file = resolve_path(args.output_file)

    rows = load_candidate_rows(candidate_file, args.limit)
    example_bank = read_json(example_bank_file)
    cached = load_cache(cache_file)
    generator = make_generator(args)

    pending = [row for row in rows if int(row["row_id"]) not in cached]
    print(f"Rows: {len(rows)}, cached: {len(cached)}, pending: {len(pending)}, backend: {generator.name}")

    for batch in tqdm(list(batch_iter(pending, args.batch_size)), desc="LLM rerank"):
        if generator.name == "fallback":
            outputs = [candidate_labels(row, args.max_candidates)[0] for row in batch]
            prompts = [""] * len(batch)
        else:
            messages_batch = [
                build_prompt(row, example_bank, args.max_candidates, args.examples_per_candidate)
                for row in batch
            ]
            prompts = [generator.format_prompt(messages) for messages in messages_batch]
            outputs = generator.generate(prompts)

        cache_rows = []
        for row, raw_text, prompt in zip(batch, outputs, prompts):
            labels = candidate_labels(row, args.max_candidates)
            fallback = labels[0]
            parsed = raw_text if generator.name == "fallback" else parse_label_from_text(raw_text, labels)
            label = parsed or fallback
            cache_row = {
                "row_id": int(row["row_id"]),
                "label": label,
                "fallback_label": fallback,
                "raw_text": raw_text,
                "backend": generator.name,
                "used_fallback": parsed is None,
            }
            if args.store_prompts:
                cache_row["prompt"] = prompt
            cache_rows.append(cache_row)
            cached[int(row["row_id"])] = cache_row
        append_jsonl(cache_file, cache_rows)

    predictions = {int(row["row_id"]): cached[int(row["row_id"])]["label"] for row in rows}
    write_submission(input_csv, output_file, predictions)
    print(f"Saved predictions to {output_file}")

    input_df = read_relation_csv(input_csv)
    if LABEL_COL in input_df.columns:
        correct = 0
        total = 0
        for row in rows:
            row_id = int(row["row_id"])
            gold = str(input_df.loc[row_id, LABEL_COL])
            if predictions[row_id] == gold:
                correct += 1
            total += 1
        print(f"Accuracy on labeled input: {correct / max(total, 1):.4f} ({correct}/{total})")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rerank relation candidates with a local LLM.")
    parser.add_argument("--input_csv", default="dataset/test.csv")
    parser.add_argument("--candidate_file", default="llm_cache/test_candidates.jsonl")
    parser.add_argument("--example_bank", default="llm_cache/example_bank.json")
    parser.add_argument("--output_file", default="../contest/submission_llm.csv")
    parser.add_argument("--cache_file", default="llm_cache/llm_predictions.jsonl")
    parser.add_argument("--model_name_or_path", default="Qwen/Qwen3-32B")
    parser.add_argument("--backend", choices=["auto", "vllm", "transformers", "fallback"], default="auto")
    parser.add_argument("--tensor_parallel_size", type=int, default=4)
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--max_model_len", type=int, default=8192)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_candidates", type=int, default=20)
    parser.add_argument("--examples_per_candidate", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_new_tokens", type=int, default=24)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--store_prompts", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    predict(parse_args())
