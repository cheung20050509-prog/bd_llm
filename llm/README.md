# Local LLM Pipeline

This folder adds a local-LLM reranking pipeline on top of the table semantic relation extraction data.

## Files

- `build_example_bank.py`: sample few-shot examples from `dataset/Train_Set`.
- `build_candidates.py`: build topK candidates with lexical recall and optional DeBERTa topK.
- `local_llm_predict.py`: rerank candidates with a local LLM, with JSONL resume cache and strict label parsing.
- `build_eval_split.py`: create a fixed labeled validation sample from training data.
- `evaluate_predictions.py`: evaluate candidate recall or a labeled submission.
- `validate_submission.py`: validate row count, columns, and label legality.

## Current Safe Submission

`../../contest/submission_llm.csv` was generated with `--backend fallback`, so it uses the candidate top1 label. It is a legal submission file, but not yet a real Qwen rerank.

## Run Qwen Rerank

After downloading a local model and clearing GPUs:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python llm/local_llm_predict.py \
  --backend transformers \
  --model_name_or_path Qwen/Qwen3-32B \
  --input_csv dataset/test.csv \
  --candidate_file llm_cache/test_candidates.jsonl \
  --example_bank llm_cache/example_bank.json \
  --cache_file llm_cache/qwen3_32b_predictions.jsonl \
  --output_file ../contest/submission_llm_qwen3_32b.csv \
  --batch_size 4 \
  --max_candidates 20 \
  --examples_per_candidate 1
```

If `vllm` is installed and compatible, use `--backend vllm --tensor_parallel_size 4` for faster serving.
