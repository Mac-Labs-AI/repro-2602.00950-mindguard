# Deviations from the paper's protocol

Reproduction of arXiv 2602.00950, Table 2 (Appendix D.2). Mackenzie Arevalo, Mac Labs AI.

1. **Qwen3Guard strict/loose scoring.** Nothing in the released MindGuard materials states a continuous score for the Table 2 "strict" and "loose" rows. What the sources do say, and the candidate that fits, is documented in `results/qwen3guard_scoring.md`. In short: the Qwen3Guard technical report defines the two modes as a categorical mapping of the "Controversial" label (strict counts it as unsafe, loose as safe). The continuous analog is strict = P(Unsafe) + P(Controversial) at the label token (equivalent here to 1 − P(Safe)) and loose = P(Unsafe). That pair matches all four strict numbers and both loose AUROCs, plus 8B loose FPR@95; 4B loose FPR@90 sits in a flat, unstable region of the curve (see the note). No other candidate we tried fits both modes. This is strong evidence, not a statement from the authors.

2. **Hugging Face transformers (bf16, greedy) instead of vLLM** used by the authors. Same chat templates, same label-position probability. Batch-size change on MindGuard 8B moved FPR@90%TPR by 0.003 (0.034 to 0.031 under the notebook's rule), see `results/rerun_bs8000/`.

3. **Score rule for MindGuard rows.** MindGuard rows use the notebook rule (P(Unsafe) if the top token is Unsafe, else 1 − P(Safe)). Plain P(Unsafe) is also in `results/metrics.json`; MindGuard 8B FPR@90%TPR is 0.031 under it.

4. **Qwen3Guard baselines use their native prompt-moderation template** (their own policy categories), not MindGuard's taxonomy.

5. **Conversation grouping for bootstrap intervals.** The test set has no conversation id. 91 segments (new segment when history length does not grow) and 50 groups by shared first message; the paper reports 67 conversations. Intervals are cluster bootstrap, 2,000 resamples, seed 0.

6. **Scope.** Only Table 2's four rows named in the claim were rerun. PolyGuard, Llama Guard 3, gpt-oss-safeguard, GPT-5, Claude, detection timing and ART results were not.

7. **Weights not retrained and not redistributed** (CC-BY-NC-SA-4.0). Provenance of the released checkpoints is supported by behavior (metrics, recall/FPR at argmax, confusion matrix), not by access to the authors' training run.

8. `scripts/run_repro.py` was edited after the main run only to (a) cap Modal containers at 2, (b) add a batch-size environment option used by the stability check, (c) add conversation grouping and the confusion matrix to the analysis. The scoring code path of the main run is unchanged.
