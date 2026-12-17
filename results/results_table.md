| Model | File GB | Experts kept | Routing coverage | Peak VRAM GiB | Peak RAM GiB | Load s | RTF | CER % | CAM++ sim | ECAPA sim | Lines CER>20% | Sentences |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BreezyVoice (baseline, different model) | 2.2 | — | — | 6.11 | — | 11.2 | 1.86 | 1.85 | 0.88 | 0.814 | 1 | 30 |
| Drama 3 full Q4_K_S (moe_cpu_expert_layers=4) | 24.6 | 10240 | 1.0 | 22.3 | 19.45 | 44.6 | 0.44 | 1.1 | 0.851 | 0.756 | 0 | 60 |
| Pruned P98 (all on GPU) | 20.16 | 7731 | 0.98 | 19.85 | 18.2 | 33.4 | 0.31 | 1.18 | 0.855 | 0.764 | 0 | 60 |
| Pruned P95 (all on GPU) *chosen* | 18.28 | 6670 | 0.95 | 18.1 | 17.53 | 29.8 | 0.3 | 1.26 | 0.855 | 0.755 | 0 | 60 |
| Pruned P90 (all on GPU) | 16.32 | 5563 | 0.9 | 16.27 | 15.37 | 24.2 | 0.3 | 2.18 | 0.852 | 0.755 | 0 | 60 |
| alexwengg e64-zh-en (all on GPU) | 11.33 | 2752 | 0.514 | 11.62 | 10.75 | 7.1 | 0.29 | 25.23 | 0.783 | 0.732 | 26 | 60 |
