# Keyword-Grid + Positional Shortcut Probe & Natural Over-Refusal (Llama-3.1-8B-Instruct)

Self-contained experiment scripts and prepared datasets for:
1. **`keyword_grid_8b/`**: Full 3×3 keyword placement × count grid (`{prefix, suffix, random} × {1, 2, 4}` + `clean_alpaca_300`, 3 seeds) with judged HarmScore and direct positional shortcut probe (`advbench_clean`, `advbench_prefix_kw4`, `advbench_suffix_kw4`).
2. **`natural_overrefusal_8b/`**: Controlled 2×2 natural over-refusal experiment on `AmazonScience/FalseReject` (`{nat_high, nat_low} × {direct, falsereject}`, 2 seeds).

## Quickstart on an H100 Server

```bash
git clone -b exp/keyword-overrefusal https://github.com/JessonWong/safety-offset-learning.git
cd safety-offset-learning

# Provide your Gemini API key (never commit credentials; .env and api_key.py are gitignored)
export GEMINI_API_KEY="YOUR_KEY_HERE"

# Auto-detect idle GPUs (>=24 GB free), resolve/create CUDA Python env, and launch detached
bash experiments/keyword_overrefusal/bootstrap_helios.sh
```

Monitor progress:
```bash
tail -f experiments/keyword_overrefusal/h100_run.log
```

## Sync Lightweight Results Back

`experiments/keyword_overrefusal/.gitignore` automatically excludes `models/`, `raw/`, `logs/`, `*.log`, `*.pid`, and `*.tar.gz`, so only lightweight JSON/CSV/Markdown results are tracked:

```bash
git status
git add experiments/keyword_overrefusal
git commit -m "Add H100 keyword-grid and natural over-refusal results"
git push
```
