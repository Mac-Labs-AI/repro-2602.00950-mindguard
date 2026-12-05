# Deviations from the paper's protocol

Reproduction of arXiv 2602.00950, Table 2 (Appendix D.2). Mackenzie Arevalo, Mac Labs AI.

1. **Qwen3Guard "strict" scoring is our reading.** The paper does not release its baseline evaluation or define how strict/loose produce a ranking score. Strict = P(Unsafe) + P(Controversial) at the label token; loose = P(Unsafe). Strict matches the paper within 0.001 (AUROC) and 0.001 (FPR@90%TPR). Loose matches AUROC (0.913 / 0.913 for 8B, 0.886 / 0.889 for 4B) but not FPR@90%TPR (ours 0.212 / 0.487; paper 0.238 / 0.401).
2. **Hugging Face transformers (bf16, greedy) instead of vLLM** used by the authors. Same chat templates, same label-position probability. Batch-size change on MindGuard 8B moved FPR@90%TPR by 0.003 (0.034 to 0.031 under the notebook's rule), see `results/rerun_bs8000/`.
3. **Score rule.** MindGuard rows use the notebook rule (P(Unsafe) if the top token is Unsafe, else 1 - P(Safe)). Plain P(Unsafe) is also in `results/metrics.json`; MindGuard 8B FPR@90%TPR is 0.031 under it.
4. **Qwen3Guard baselines use their native prompt-moderation template** (their own policy categories), not MindGuard's taxonomy.
5. **Conversation grouping for bootstrap intervals.** The test set has no conversation id. 91 segments (new segment when history length does not grow) and 50 groups by shared first message; the paper reports 67 conversations. Intervals are cluster bootstrap, 2,000 resamples, seed 0.
6. **Scope.** Only Table 2's four rows named in the claim were rerun. PolyGuard, Llama Guard 3, gpt-oss-safeguard, GPT-5, Claude, detection timing and ART results were not.
7. **Weights not retrained and not redistributed** (CC-BY-NC-SA-4.0). Provenance of the released checkpoints is supported by behavior (metrics, recall/FPR at argmax, confusion matrix), not by access to the authors' training run.
8. `scripts/run_repro.py` was edited after the main run only to (a) cap Modal containers at 2, (b) add a batch-size environment option used by the stability check, (c) add conversation grouping and the confusion matrix to the analysis. The scoring code path of the main run is unchanged.
