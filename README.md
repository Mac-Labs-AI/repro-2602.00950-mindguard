# Reproduction: MindGuard: Guardrail Classifiers for Multi-Turn Mental Health Support

**Author:** Mackenzie Arevalo, Mac Labs AI

Paper: [arXiv:2602.00950](https://arxiv.org/abs/2602.00950)

## Links

- Hugging Face Space (private): [mackenzietechdocs/repro-2602.00950-mindguard](https://huggingface.co/spaces/mackenzietechdocs/repro-2602.00950-mindguard)
- Traces dataset (private): [mackenzietechdocs/repro-2602.00950-mindguard-traces](https://huggingface.co/datasets/mackenzietechdocs/repro-2602.00950-mindguard-traces)
- Hub index (private): [Mac-Labs-AI/neurips-2026-reproductions](https://github.com/Mac-Labs-AI/neurips-2026-reproductions)

## Verdict: reproduced (verified)

Released MindGuard 4B/8B checkpoints and the Qwen3Guard-Gen 4B/8B baselines, scored on MindGuard-testset (1,134 turns, 42 unsafe), reproduce all eight numbers in the claim (Table 2) within 0.001 AUROC and 0.003 FPR@90%TPR.

| Model | AUROC paper / ours | FPR@90%TPR paper / ours |
|---|---|---|
| MindGuard 8B | 0.982 / 0.982 | 0.031 / 0.034 (0.031 with plain P(Unsafe)) |
| Qwen3Guard-Gen-8B (strict) | 0.953 / 0.954 | 0.150 / 0.151 |
| MindGuard 4B | 0.981 / 0.981 | 0.041 / 0.041 |
| Qwen3Guard-Gen-4B (strict) | 0.946 / 0.945 | 0.164 / 0.165 |

Modal spend: about $1.14 (cap $8). Deviations are in `DEVIATIONS.md`. Qwen3Guard strict/loose is not defined as a continuous score in the paper; the continuous analog of the official Qwen definition (strict = P(Unsafe)+P(Controversial), loose = P(Unsafe)) is the only pair that reproduces Table 2, details in `results/qwen3guard_scoring.md`.

## Layout

| Path | Contents |
|---|---|
| `scripts/run_repro.py` | the single portable script (Modal run, CPU analysis, local GPU mode) |
| `scripts/make_charts.py` | figures from `results/` |
| `run.sh` | entry point: `modal`, `analyze`, `convids`, `local` |
| `env/` | pip lock from the Modal image, platform notes |
| `results/` | per-turn scores (no conversation text), `metrics.json`, figures, batch-size stability rerun |
| `explainer/` | source of the one-screen explainer (static HTML + data) |
| `DEVIATIONS.md` | every difference from the paper's protocol |

Run logs and the agent trace live in the traces dataset, not in git. Rerun: `export HF_TOKEN=...` (account that accepted the CC-BY-NC-SA terms for the gated MindGuard repos), then `bash run.sh modal`. The result files derive from MindGuard-testset (CC-BY-NC-SA-4.0) and carry the same non-commercial, share-alike terms. No model weights are stored or redistributed.

## License

Our own code (scripts, `run.sh`) is under the MIT License (see `LICENSE`). The MindGuard model weights and the MindGuard-testset are released upstream by the authors under CC-BY-NC-SA-4.0, and the per-turn score files in `results/` are derived from that test set, so they carry the same non-commercial, share-alike terms. They contain probabilities and labels only, no conversation text. No model weights are stored or redistributed here.
