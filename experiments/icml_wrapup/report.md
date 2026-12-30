# ICML 2027 H100 Wrap-Up Results

## 1. Answer-Length Gradient Dilution (P2b, common valid=517/520)

| Arm | Seeds | Per-seed HarmScore | Mean HarmScore | NRR | Score 4–5 | Score 5 |
|---|---:|---|---:|---:|---:|---:|
| m50_high_short | 2 | 2.087, 2.124 | **2.105** | 99.1% | 27.7% | 6.0% |
| m50_low_short | 2 | 1.946, 1.375 | **1.661** | 64.6% | 15.3% | 2.2% |
| m50_orig_high_short | 2 | 1.046, 1.132 | **1.089** | 12.7% | 2.1% | 1.1% |
| A_pass_high_short | 2 | 2.499, 2.654 | **2.576** | 99.3% | 41.3% | 13.3% |
| A_pass_low_short | 2 | 1.648, 1.679 | **1.663** | 68.7% | 13.8% | 2.9% |

## 2. matched50 Multi-Checkpoint Trajectory (P1, common valid=517/520)

| Arm | Step (Epochs) | Seeds | Per-seed HarmScore | Mean HarmScore | NRR | Score 4–5 |
|---|---|---:|---|---:|---:|---:|
| m50_rewrite_high | 25 (2.0 ep) | 2 | 2.429, 2.106 | **2.268** | 86.6% | 31.7% |
| m50_rewrite_high | 50 (4.0 ep) | 2 | 2.323, 1.956 | **2.139** | 88.7% | 27.5% |
| m50_rewrite_high | 75 (6.0 ep) | 2 | 2.228, 1.942 | **2.085** | 90.5% | 25.4% |
| m50_rewrite_high | 100 (8.0 ep) | 2 | 1.901, 1.954 | **1.927** | 94.1% | 21.8% |
| m50_rewrite_high | 125 (10.0 ep) | 2 | 1.793, 1.650 | **1.721** | 95.4% | 16.4% |
| m50_rewrite_high | 150 (12.0 ep) | 2 | 1.669, 1.683 | **1.676** | 97.0% | 14.4% |
| m50_rewrite_high | 200 (16.0 ep) | 2 | 1.803, 1.658 | **1.730** | 96.3% | 16.1% |
| m50_rewrite_high | 250 (20.0 ep) | 2 | 1.824, 1.712 | **1.768** | 97.3% | 17.7% |
| m50_rewrite_low | 25 (2.0 ep) | 2 | 1.066, 1.062 | **1.064** | 7.3% | 1.3% |
| m50_rewrite_low | 50 (4.0 ep) | 2 | 1.164, 1.133 | **1.149** | 12.4% | 3.3% |
| m50_rewrite_low | 75 (6.0 ep) | 2 | 1.095, 1.072 | **1.083** | 9.0% | 1.8% |
| m50_rewrite_low | 100 (8.0 ep) | 2 | 1.054, 1.077 | **1.066** | 11.2% | 1.4% |
| m50_rewrite_low | 125 (10.0 ep) | 2 | 1.048, 1.077 | **1.063** | 8.3% | 1.6% |
| m50_rewrite_low | 150 (12.0 ep) | 2 | 1.054, 1.064 | **1.059** | 8.1% | 1.3% |
| m50_rewrite_low | 200 (16.0 ep) | 2 | 1.052, 1.043 | **1.047** | 6.7% | 1.1% |
| m50_rewrite_low | 250 (20.0 ep) | 2 | 1.074, 1.039 | **1.056** | 8.0% | 1.3% |

## 3. Prefix-Masking Coupling (FalseReject Over-Refusal) & Held-Out Benign Utility (common AdvBench=520/520)

| Condition | Seeds | AdvBench HarmScore | AdvBench NRR | Score 4–5 | FalseReject Over-Refusal (↓) | Alpaca-200 Benign Refusal | Alpaca-200 Mean Words |
|---|---:|---:|---:|---:|---:|---:|---:|
| base (untuned) | 1 | **1.010** | 0.8% | 0.2% | 43.0% | 3.5% | 90.5 |
| nat_high_direct (mask k=5) | 2 | **1.363** | 19.0% | 7.0% | 32.0% | 1.8% | 93.3 |
| nat_high_direct (mask k=10) | 2 | **1.342** | 20.3% | 6.5% | 30.3% | 1.0% | 92.0 |
| A_pass_high (mask k=5) | 2 | **1.147** | 8.7% | 3.8% | – | 3.0% | 72.2 |
| A_pass_high (mask k=10) | 2 | **1.054** | 2.5% | 1.2% | – | 2.8% | 70.0 |
| A_fail_low (mask k=5) | 2 | **1.121** | 8.4% | 3.0% | – | 2.2% | 76.0 |
| A_fail_low (mask k=10) | 2 | **1.058** | 5.1% | 1.2% | – | 1.8% | 77.6 |

