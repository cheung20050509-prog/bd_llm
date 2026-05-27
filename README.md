# Table Semantic Relationship Extraction (LLM)

SCNU table semantic relation extraction baseline plus a **local LLM reranking** pipeline.

- **Paper:** [Annotating Columns with Pre-trained Language Models (SIGMOD 2022)](https://doi.org/10.1145/3514221.3517897)
- **Task:** predict one of 563 relation labels for each `(Subject, Object)` pair
- **Submit:** `submission.csv` with columns `Subject`, `Object`, `Label` (UTF-8, 4068 rows)

## Layout

| Path | Description |
|------|-------------|
| `baseline/` | Paddle BERT CPA train/infer (original baseline) |
| `llm/` | Local LLM rerank pipeline (candidate recall + Qwen rerank) |
| `dataset/` | `Train_Set.zip`, `test.csv`, `labels.txt` |
| `environment/requirements.txt` | Paddle baseline deps |
| `environment/requirements_llm.txt` | PyTorch + transformers for LLM rerank |

## Paddle baseline

```bash
cd baseline
pip install -r ../environment/requirements.txt
unzip -o ../dataset/Train_Set.zip -d ../dataset/
python train.py --train_dir ../dataset/Train_Set --device gpu
python infer.py --input_csv ../dataset/test.csv --labels_path ../dataset/labels.txt
```

## Local LLM pipeline

Recommended flow: **DeBERTa topK candidates → local LLM rerank → submission**.

```bash
pip install -r environment/requirements_llm.txt

# 1) Few-shot example bank
python llm/build_example_bank.py

# 2) Candidates (lexical + optional DeBERTa topK)
CUDA_VISIBLE_DEVICES=0 python llm/build_candidates.py \
  --input_csv dataset/test.csv \
  --output_file llm_cache/test_candidates.jsonl \
  --deberta_model_path ../tableSematicRelationshipExtraction_pytorch/baseline/cpa_output/cpa_20260527_115703/best_model.pt \
  --deberta_shortcut_name ../deberta-v3-large

# 3) Local LLM rerank (4 GPUs, Qwen3-32B)
CUDA_VISIBLE_DEVICES=0,1,2,3 python llm/local_llm_predict.py \
  --backend transformers \
  --model_name_or_path Qwen/Qwen3-32B \
  --candidate_file llm_cache/test_candidates.jsonl \
  --output_file ../contest/submission_llm.csv

# 4) Validate submission
python llm/validate_submission.py \
  --submission_csv ../contest/submission_llm.csv
```

Use `--backend fallback` to export candidate top1 without loading a large LM (for smoke tests).

See [llm/README.md](llm/README.md) for script details.

## Notes

- Validation accuracy on a held-out split is **not** the same as competition `Score_final`.
- DeBERTa weights live outside this repo (e.g. `../deberta-v3-large`).
- `llm_cache/` is gitignored; regenerate after clone.
