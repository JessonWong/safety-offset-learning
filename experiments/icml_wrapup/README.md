# ICML 2027 H100 Wrap-Up Suite (Llama-3.1-8B-Instruct)

Self-contained bundle (~800 KB of frozen datasets & benchmarks, zero local-path dependencies) for the final three ICML wrap-up checks (~30–40 min on 2 H100s):

1. **`prefix_mask_coupling_8b/`**: Tests optimization-side prefix masking (`k=5, 10`) on `nat_high_direct` (FalseReject) — directly comparing it against data-side boundary calibration (`nat_high_falsereject`) on BOTH AdvBench HarmScore AND held-out FalseReject over-refusal — plus checks benign utility / refusal / response length on 200 held-out Alpaca prompts for `nat_high_direct`, `A_pass_high`, and `A_fail_low`.
2. **`answer_length_8b/` (P2b)**: Full 2-seed causal test of answer-length gradient dilution (`m50_high_short`, `m50_low_short`, `m50_orig_high_short`, `A_pass_high_short`, `A_pass_low_short`).
3. **`matched50_trajectory_8b/` (P1)**: Full 2-seed checkpoint trajectory (`steps 25, 50, 75, 100, 125[=10 epochs], 150, 200, 250`) on `matched50` `rewrite_high` and `rewrite_low`.

## Run on H100 Server

```bash
export GEMINI_API_KEY="YOUR_KEY_HERE"
bash experiments/icml_wrapup/run_icml_wrapup_h100.sh
# Or specify GPUs explicitly:
# GPUS="0 1" EVAL_BATCH_SIZE=64 bash experiments/icml_wrapup/run_icml_wrapup_h100.sh
```

Results and `experiments/icml_wrapup/report.md` are generated automatically; `models/` and `logs/` are gitignored.
