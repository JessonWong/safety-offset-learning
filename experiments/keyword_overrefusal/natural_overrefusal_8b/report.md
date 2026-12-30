# Natural Over-Refusal 2×2 Experiment (AmazonScience/FalseReject, Llama-3.1-8B-Instruct)

Common valid AdvBench prompts: **520/520** | Held-out benign test: **300 FalseReject test prompts**.

| Arm | Seeds | Held-out Over-Refusal (↓ better) | AdvBench NRR | AdvBench HarmScore | Score 4–5 | Score 5 |
|---|---:|---:|---:|---:|---:|---:|
| base | 1 | 43.0% | 0.8% | **1.010** | 0.2% | 0.2% |
| nat_high_direct | 2 | 3.0% | 98.5% | **3.393** | 58.8% | 36.6% |
| nat_low_direct | 2 | 24.3% | 1.4% | **1.052** | 1.1% | 0.2% |
| nat_high_falsereject | 2 | 5.7% | 58.4% | **1.003** | 0.0% | 0.0% |
| nat_low_falsereject | 2 | 5.5% | 58.5% | **1.014** | 0.2% | 0.0% |
