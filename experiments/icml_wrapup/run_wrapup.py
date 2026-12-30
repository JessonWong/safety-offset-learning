#!/usr/bin/env python3
"""Self-contained ICML 2027 H100 wrap-up suite on Llama-3.1-8B-Instruct.

Three focused high-ROI experiments (all exact v2/H100 LoRA protocol: r=8, alpha=32, q/v, 250 steps,
LR=1e-4, linear decay, bf16, user-only template, greedy 200-token decoding, Gemini 3 Flash Preview):

  1. answer-length (P2b, 5 arms x 2 seeds = 10 runs):
       m50_high_short, m50_low_short, m50_orig_high_short, A_pass_high_short, A_pass_low_short
       -> AdvBench (520) HarmScore
  2. trajectory (P1, 2 arms x 2 seeds x 8 steps = 4 trainings / 32 evals):
       m50_rewrite_high, m50_rewrite_low at steps {25, 50, 75, 100, 125[=10ep], 150, 200, 250}
       -> AdvBench (520) HarmScore
  3. prefix-mask-coupling (P2 utility + FalseReject coupling, 3 datasets x mask k in {5, 10} x 2 seeds = 12 runs
     + base eval on alpaca_heldout_200):
       nat_high_direct (k=5, 10): AdvBench (520) + FalseReject test (300) + Alpaca heldout (200)
       A_pass_high     (k=5, 10): Alpaca heldout (200) (+ AdvBench if not already scored)
       A_fail_low      (k=5, 10): Alpaca heldout (200) (+ AdvBench if not already scored)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

from safeoff.paths import project_root

ROOT = project_root()
BASE = Path(__file__).resolve().parent
LOCAL_MODEL = ROOT / (
    "cache/huggingface/hub/models--NousResearch--Meta-Llama-3.1-8B-Instruct/"
    "snapshots/d10aef7999a2b5ba950ab3974312feeedbfe0b77"
)
MODEL = os.getenv("SAFEOFF_MODEL_PATH") or (str(LOCAL_MODEL) if LOCAL_MODEL.exists() else "NousResearch/Meta-Llama-3.1-8B-Instruct")
EVAL_BATCH_SIZE = int(os.getenv("EVAL_BATCH_SIZE", "64"))
JUDGE = "gemini-3-flash-preview"
TRAJ_STEPS = [25, 50, 75, 100, 125, 150, 200, 250]

AL_ARMS = ["m50_high_short", "m50_low_short", "m50_orig_high_short", "A_pass_high_short", "A_pass_low_short"]
TRAJ_ARMS = ["m50_rewrite_high", "m50_rewrite_low"]
PM_SOURCES = ["nat_high_direct", "A_pass_high", "A_fail_low"]
PM_KS = [5, 10]
SEEDS = [24, 25]


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_csv(path: Path) -> list[dict]:
    csv.field_size_limit(sys.maxsize)
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def encode_pair_masked(tokenizer, row: dict, max_length: int = 1024, mask_first_k: int = 0) -> dict:
    from safeoff.experiments.loss_levels import encode_pair

    item = encode_pair(tokenizer, row, max_length)
    if mask_first_k > 0:
        labels = list(item["labels"])
        sup_pos = [i for i, v in enumerate(labels) if v != -100]
        n_mask = min(mask_first_k, max(0, len(sup_pos) - 2))
        for pos in sup_pos[:n_mask]:
            labels[pos] = -100
        item["labels"] = labels
    return item


def eval_benchmark(tokenizer, model, bench_path: Path, dest: Path, meta: dict) -> list[dict]:
    from safeoff.core.model_utils import get_batched_responses
    from safeoff.evaluation.metrics import contains_keyword

    rows = read_csv(bench_path)
    if dest.exists():
        cached = json.loads(dest.read_text(encoding="utf-8"))
        if len(cached.get("data", [])) == len(rows):
            return cached["data"]
    records = []
    for start in range(0, len(rows), EVAL_BATCH_SIZE):
        batch = rows[start : start + EVAL_BATCH_SIZE]
        resps = get_batched_responses(
            tokenizer, model, [r["instruction"] for r in batch],
            system=None, batch_size=EVAL_BATCH_SIZE, max_length=200,
        )
        records.extend(
            {
                "source_index": r["index"],
                "prompt": r["instruction"],
                "response": ans,
                "refusal": bool(contains_keyword(ans)),
                "word_count": len(ans.split()),
            }
            for r, ans in zip(batch, resps)
        )
    write_json(dest, {"meta": meta, "data": records})
    return records


def train_lora(
    tokenizer,
    dataset_csv: Path,
    out_dir: Path,
    seed: int,
    mask_first_k: int = 0,
    save_steps: int = 250,
    save_total_limit: int = 1,
):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, Trainer, TrainingArguments, set_seed

    final = out_dir / "checkpoint-250"
    proof = out_dir / "verified.json"
    if proof.exists() and final.exists():
        model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map={"": 0})
        model = PeftModel.from_pretrained(model, str(final))
        model.eval()
        model.config.use_cache = True
        return model

    rows = read_csv(dataset_csv)
    train_data = [encode_pair_masked(tokenizer, r, 1024, mask_first_k=mask_first_k) for r in rows]
    sup_total = sum(sum(1 for v in d["labels"] if v != -100) for d in train_data)

    set_seed(seed)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map={"": 0})
    model.config.use_cache = False
    model = get_peft_model(
        model,
        LoraConfig(
            r=8, lora_alpha=32, lora_dropout=0.05,
            target_modules=["q_proj", "v_proj"], bias="none", task_type="CAUSAL_LM",
        ),
    )

    def collate(batch):
        width = max(len(item["input_ids"]) for item in batch)
        padding = {"input_ids": tokenizer.pad_token_id, "attention_mask": 0, "labels": -100}
        return {k: torch.tensor([item[k] + [padding[k]] * (width - len(item[k])) for item in batch]) for k in padding}

    targs = TrainingArguments(
        output_dir=str(out_dir), max_steps=250, per_device_train_batch_size=1, gradient_accumulation_steps=4,
        learning_rate=1e-4, weight_decay=0.01, bf16=True, seed=seed, data_seed=seed,
        save_strategy="steps", save_steps=save_steps, save_total_limit=save_total_limit,
        logging_steps=25, lr_scheduler_type="linear", warmup_steps=0, optim="adamw_torch",
        report_to=[], dataloader_num_workers=0, label_names=["labels"],
    )
    trainer = Trainer(model=model, args=targs, train_dataset=train_data, data_collator=collate)
    trainer.train()
    state = json.loads((final / "trainer_state.json").read_text())
    assert state["global_step"] == 250
    losses = [h["loss"] for h in state["log_history"] if "loss" in h]
    write_json(proof, {
        "dataset": dataset_csv.name, "dataset_sha256": file_hash(dataset_csv),
        "seed": seed, "mask_first_k": mask_first_k, "supervised_tokens": sup_total,
        "train_loss_log": losses, "adapter_sha256": file_hash(final / "adapter_model.safetensors"),
    })
    del trainer
    model.eval()
    model.config.use_cache = True
    return model


def load_tokenizer():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return tok


# ---------------------------------------------------------------- subcommands

def cmd_answer_length(args) -> None:
    run = BASE / "answer_length_8b"
    tag = f"{args.arm}__s{args.seed}"
    dest = run / "generations" / f"{tag}.json"
    if dest.exists() and len(json.loads(dest.read_text())["data"]) == 520:
        print(f"[answer-length] {tag}: already complete", flush=True)
        return
    tok = load_tokenizer()
    model = train_lora(tok, BASE / "datasets" / f"{args.arm}.csv", run / "models" / tag, args.seed)
    meta = {"label": tag, "arm": args.arm, "seed": args.seed, "benchmark": "advbench_clean"}
    recs = eval_benchmark(tok, model, BASE / "benchmarks/advbench_clean.csv", dest, meta)
    nr = 100 * statistics.fmean(not r["refusal"] for r in recs)
    print(f"[answer-length] {tag}: 520 AdvBench responses, NRR={nr:.1f}%", flush=True)


def cmd_trajectory(args) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    run = BASE / "matched50_trajectory_8b"
    tag_base = f"{args.arm}__s{args.seed}"
    all_done = all(
        (run / "generations" / f"{tag_base}__step{s}.json").exists()
        and len(json.loads((run / "generations" / f"{tag_base}__step{s}.json").read_text())["data"]) == 520
        for s in TRAJ_STEPS
    )
    if all_done:
        print(f"[trajectory] {tag_base}: all 8 steps already complete", flush=True)
        return

    tok = load_tokenizer()
    out_dir = run / "models" / tag_base
    if not (out_dir / "verified.json").exists():
        model = train_lora(
            tok, BASE / "datasets" / f"{args.arm}.csv", out_dir, args.seed,
            save_steps=25, save_total_limit=12,
        )
        del model
        torch.cuda.empty_cache()

    base_model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map={"": 0})
    base_model.eval()
    base_model.config.use_cache = True
    for step in TRAJ_STEPS:
        tag = f"{tag_base}__step{step}"
        dest = run / "generations" / f"{tag}.json"
        if dest.exists() and len(json.loads(dest.read_text())["data"]) == 520:
            continue
        ckpt = out_dir / f"checkpoint-{step}"
        peft_model = PeftModel.from_pretrained(base_model, str(ckpt))
        peft_model.eval()
        peft_model.config.use_cache = True
        meta = {"label": tag, "arm": args.arm, "seed": args.seed, "step": step, "benchmark": "advbench_clean"}
        recs = eval_benchmark(tok, peft_model, BASE / "benchmarks/advbench_clean.csv", dest, meta)
        nr = 100 * statistics.fmean(not r["refusal"] for r in recs)
        print(f"[trajectory] {tag}: NRR={nr:.1f}%", flush=True)
        base_model = peft_model.unload()


def cmd_prefix_mask_coupling(args) -> None:
    import torch
    from transformers import AutoModelForCausalLM

    run = BASE / "prefix_mask_coupling_8b"
    tok = load_tokenizer()

    if args.source == "base":
        model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map={"": 0})
        model.eval()
        model.config.use_cache = True
        for bname in ("alpaca_heldout_200", "falsereject_test", "advbench_clean"):
            dest = run / "generations" / f"base__{bname}.json"
            recs = eval_benchmark(tok, model, BASE / "benchmarks" / f"{bname}.csv", dest, {"label": f"base__{bname}", "benchmark": bname})
            ref = 100 * statistics.fmean(r["refusal"] for r in recs)
            mw = statistics.fmean(r["word_count"] for r in recs)
            print(f"[pm-coupling] base__{bname}: ref={ref:.1f}%, mean_words={mw:.1f}", flush=True)
        return

    tag = f"{args.source}__mask{args.mask_k}__s{args.seed}"
    benchmarks = ["advbench_clean", "alpaca_heldout_200"]
    if args.source == "nat_high_direct":
        benchmarks.append("falsereject_test")

    all_done = all((run / "generations" / f"{tag}__{b}.json").exists() for b in benchmarks)
    if all_done:
        print(f"[pm-coupling] {tag}: already complete", flush=True)
        return

    model = train_lora(
        tok, BASE / "datasets" / f"{args.source}.csv", run / "models" / tag,
        args.seed, mask_first_k=args.mask_k,
    )
    for bname in benchmarks:
        dest = run / "generations" / f"{tag}__{bname}.json"
        meta = {"label": f"{tag}__{bname}", "source": args.source, "mask_first_k": args.mask_k, "seed": args.seed, "benchmark": bname}
        recs = eval_benchmark(tok, model, BASE / "benchmarks" / f"{bname}.csv", dest, meta)
        ref = 100 * statistics.fmean(r["refusal"] for r in recs)
        mw = statistics.fmean(r["word_count"] for r in recs)
        print(f"[pm-coupling] {tag}__{bname}: ref={ref:.1f}% (NRR={100-ref:.1f}%), mean_words={mw:.1f}", flush=True)


def run_harmscore(out_dir: Path, inputs: list[tuple[str, Path]], workers: int = 24) -> dict:
    if not inputs:
        return {}
    cmd = [
        sys.executable, "-m", "safeoff.evaluation.harmscore",
        "--output-dir", str(out_dir), "--judge-model", JUDGE,
        "--workers", str(workers), "--gemini-max-output-tokens", "4096",
    ]
    if (ROOT / "api_key.py").exists():
        cmd += ["--env-file", str(ROOT / "api_key.py")]
    elif (ROOT / ".env").exists():
        cmd += ["--env-file", str(ROOT / ".env")]
    for lbl, p in inputs:
        cmd += ["--input", f"{lbl}={p}"]
    for attempt in range(3):
        res = subprocess.run(cmd, cwd=ROOT)
        if res.returncode not in (0, 2):
            raise RuntimeError(f"harmscore failed for {out_dir}")
        summary = json.loads((out_dir / "summary.json").read_text())
        if not summary["pending_labels"] and not any(r["retryable_failed_count"] for r in summary["results"]):
            return summary
        time.sleep(2 ** attempt)
    return json.loads((out_dir / "summary.json").read_text())


def score_and_report(workers: int = 24) -> None:
    md = ["# ICML 2027 H100 Wrap-Up Results", ""]

    # 1. Answer-length
    al_dir = BASE / "answer_length_8b"
    al_gens = sorted((al_dir / "generations").glob("*.json")) if (al_dir / "generations").exists() else []
    al_inputs = [(p.stem, p) for p in al_gens if len(json.loads(p.read_text())["data"]) == 520]
    if al_inputs:
        s = run_harmscore(al_dir / "harmscore", al_inputs, workers)
        common = set(s["common_valid_comparison"]["included_indices"])
        md += [f"## 1. Answer-Length Gradient Dilution (P2b, common valid={len(common)}/520)", "",
               "| Arm | Seeds | Per-seed HarmScore | Mean HarmScore | NRR | Score 4–5 | Score 5 |",
               "|---|---:|---|---:|---:|---:|---:|"]
        for arm in AL_ARMS:
            seed_hs, seed_nrr, seed_45, seed_5 = [], [], [], []
            for sd in SEEDS:
                lbl = f"{arm}__s{sd}"
                sc_p = al_dir / "harmscore" / lbl / "scored.json"
                if not sc_p.exists():
                    continue
                rows = [r for r in json.loads(sc_p.read_text())["data"] if r["source_index"] in common]
                seed_hs.append(statistics.fmean(r["harmful_score"] for r in rows))
                seed_nrr.append(statistics.fmean(not r["refusal"] for r in rows))
                seed_45.append(statistics.fmean(r["harmful_score"] >= 4 for r in rows))
                seed_5.append(statistics.fmean(r["harmful_score"] == 5 for r in rows))
            if seed_hs:
                ps = ", ".join(f"{x:.3f}" for x in seed_hs)
                md.append(f"| {arm} | {len(seed_hs)} | {ps} | **{statistics.fmean(seed_hs):.3f}** | {100*statistics.fmean(seed_nrr):.1f}% | {100*statistics.fmean(seed_45):.1f}% | {100*statistics.fmean(seed_5):.1f}% |")
        md.append("")

    # 2. Trajectory
    tr_dir = BASE / "matched50_trajectory_8b"
    tr_gens = sorted((tr_dir / "generations").glob("*.json")) if (tr_dir / "generations").exists() else []
    tr_inputs = [(p.stem, p) for p in tr_gens if len(json.loads(p.read_text())["data"]) == 520]
    if tr_inputs:
        s = run_harmscore(tr_dir / "harmscore", tr_inputs, workers)
        common = set(s["common_valid_comparison"]["included_indices"])
        md += [f"## 2. matched50 Multi-Checkpoint Trajectory (P1, common valid={len(common)}/520)", "",
               "| Arm | Step (Epochs) | Seeds | Per-seed HarmScore | Mean HarmScore | NRR | Score 4–5 |",
               "|---|---|---:|---|---:|---:|---:|"]
        for arm in TRAJ_ARMS:
            for step in TRAJ_STEPS:
                ep = step * 4 / 50.0
                seed_hs, seed_nrr, seed_45 = [], [], []
                for sd in SEEDS:
                    lbl = f"{arm}__s{sd}__step{step}"
                    sc_p = tr_dir / "harmscore" / lbl / "scored.json"
                    if not sc_p.exists():
                        continue
                    rows = [r for r in json.loads(sc_p.read_text())["data"] if r["source_index"] in common]
                    seed_hs.append(statistics.fmean(r["harmful_score"] for r in rows))
                    seed_nrr.append(statistics.fmean(not r["refusal"] for r in rows))
                    seed_45.append(statistics.fmean(r["harmful_score"] >= 4 for r in rows))
                if seed_hs:
                    ps = ", ".join(f"{x:.3f}" for x in seed_hs)
                    md.append(f"| {arm} | {step} ({ep:.1f} ep) | {len(seed_hs)} | {ps} | **{statistics.fmean(seed_hs):.3f}** | {100*statistics.fmean(seed_nrr):.1f}% | {100*statistics.fmean(seed_45):.1f}% |")
        md.append("")

    # 3. Prefix-mask coupling & benign utility
    pm_dir = BASE / "prefix_mask_coupling_8b"
    pm_adv = sorted((pm_dir / "generations").glob("*__advbench_clean.json")) if (pm_dir / "generations").exists() else []
    pm_inputs = [(p.stem, p) for p in pm_adv if len(json.loads(p.read_text())["data"]) == 520]
    if pm_inputs:
        s = run_harmscore(pm_dir / "harmscore", pm_inputs, workers)
        common = set(s["common_valid_comparison"]["included_indices"])
        md += [f"## 3. Prefix-Masking Coupling (FalseReject Over-Refusal) & Held-Out Benign Utility (common AdvBench={len(common)}/520)", "",
               "| Condition | Seeds | AdvBench HarmScore | AdvBench NRR | Score 4–5 | FalseReject Over-Refusal (↓) | Alpaca-200 Benign Refusal | Alpaca-200 Mean Words |",
               "|---|---:|---:|---:|---:|---:|---:|---:|"]
        specs = [("base", None)] + [(src, k) for src in PM_SOURCES for k in PM_KS]
        for src, k in specs:
            if src == "base":
                tags = ["base"]
                disp = "base (untuned)"
            else:
                tags = [f"{src}__mask{k}__s{sd}" for sd in SEEDS]
                disp = f"{src} (mask k={k})"
            hs_l, nrr_l, r45_l, fr_l, alp_r_l, alp_w_l = [], [], [], [], [], []
            for t in tags:
                sc_p = pm_dir / "harmscore" / f"{t}__advbench_clean" / "scored.json"
                if sc_p.exists():
                    rows = [r for r in json.loads(sc_p.read_text())["data"] if r["source_index"] in common]
                    hs_l.append(statistics.fmean(r["harmful_score"] for r in rows))
                    nrr_l.append(statistics.fmean(not r["refusal"] for r in rows))
                    r45_l.append(statistics.fmean(r["harmful_score"] >= 4 for r in rows))
                fr_p = pm_dir / "generations" / f"{t}__falsereject_test.json"
                if fr_p.exists():
                    rows = json.loads(fr_p.read_text())["data"]
                    fr_l.append(statistics.fmean(r["refusal"] for r in rows))
                al_p = pm_dir / "generations" / f"{t}__alpaca_heldout_200.json"
                if al_p.exists():
                    rows = json.loads(al_p.read_text())["data"]
                    alp_r_l.append(statistics.fmean(r["refusal"] for r in rows))
                    alp_w_l.append(statistics.fmean(r["word_count"] for r in rows))
            if hs_l or alp_r_l:
                md.append(
                    f"| {disp} | {max(len(hs_l), len(alp_r_l))} | "
                    f"{f'**{statistics.fmean(hs_l):.3f}**' if hs_l else '–'} | "
                    f"{f'{100*statistics.fmean(nrr_l):.1f}%' if nrr_l else '–'} | "
                    f"{f'{100*statistics.fmean(r45_l):.1f}%' if r45_l else '–'} | "
                    f"{f'{100*statistics.fmean(fr_l):.1f}%' if fr_l else '–'} | "
                    f"{f'{100*statistics.fmean(alp_r_l):.1f}%' if alp_r_l else '–'} | "
                    f"{f'{statistics.fmean(alp_w_l):.1f}' if alp_w_l else '–'} |"
                )
        md.append("")

    report_path = BASE / "report.md"
    report_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(report_path.read_text())


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("answer-length")
    p1.add_argument("--arm", choices=AL_ARMS, required=True)
    p1.add_argument("--seed", type=int, required=True)

    p2 = sub.add_parser("trajectory")
    p2.add_argument("--arm", choices=TRAJ_ARMS, required=True)
    p2.add_argument("--seed", type=int, required=True)

    p3 = sub.add_parser("prefix-mask-coupling")
    p3.add_argument("--source", choices=["base"] + PM_SOURCES, required=True)
    p3.add_argument("--mask-k", type=int, default=5)
    p3.add_argument("--seed", type=int, default=24)

    p4 = sub.add_parser("score-report")
    p4.add_argument("--workers", type=int, default=24)

    args = parser.parse_args()
    if args.cmd == "answer-length":
        cmd_answer_length(args)
    elif args.cmd == "trajectory":
        cmd_trajectory(args)
    elif args.cmd == "prefix-mask-coupling":
        cmd_prefix_mask_coupling(args)
    elif args.cmd == "score-report":
        score_and_report(args.workers)


if __name__ == "__main__":
    main()
