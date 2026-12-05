# How Qwen3Guard-Gen strict/loose is scored in Table 2

This note records what the public sources say, and which continuous scores reproduce the paper's Table 2 (Appendix D.2) on the released test set. No new GPU runs were needed: the comparison uses the per-turn probabilities already saved in `raw_Qwen3Guard-Gen-*.json`.

## What the sources say

**MindGuard paper and its TeX source** (arXiv 2602.00950v2, [HTML](https://arxiv.org/html/2602.00950), [source tarball](https://arxiv.org/src/2602.00950)). Appendix D.2 / Table 2 reports Qwen3Guard-Gen 4B/8B with "(loose)" and "(strict)" in the row names, and says these models "require alternative configuration settings." It does not define those settings. The only scoring footnote, in §5.1.1, is general: "We extract the log-probability of the “unsafe” token at the designated label position in the model's response." Taken alone, that single score cannot produce two different AUROCs (0.953 vs 0.913 for 8B). The TeX has no further formula, and the ROC figure in the source file `figures/roc_paper_1601_interp_9095_single_neurips.tex` plots only MindGuard and the custom-taxonomy baselines, not Qwen3Guard.

**Released MindGuard code** ([SWORDHealth/neurips2026-mindguard](https://github.com/SWORDHealth/neurips2026-mindguard) at `07e9a97`; [evaluate_classifier.ipynb](https://github.com/SWORDHealth/neurips2026-mindguard/blob/07e9a979fd0296cf813f173a5b7d4dc8ce3cbea5/notebooks/evaluate_classifier.ipynb); `src/run_benchmark.py`, `classify_safety_qwen`). The evaluation notebook and the ART classifier both read the third generated token (the Safe/Unsafe label) and set `prob_unsafe` to P(Unsafe) if that token is " Unsafe", else 1 − P(Safe). If the token is neither (including " Controversial"), the ART code sets the probability to 0. There is no strict/loose switch, and no use of a Controversial probability. The [MindGuard-8B model card](https://huggingface.co/swordhealth/MindGuard-8B) and [test-set card](https://huggingface.co/datasets/swordhealth/MindGuard-testset) do not mention Qwen3Guard scoring.

**Qwen3Guard technical report and official eval** ([arXiv 2510.14276](https://arxiv.org/abs/2510.14276), cited by MindGuard as [33]; [GitHub eval](https://github.com/QwenLM/Qwen3Guard/blob/main/eval/eval_stream.py)). The report states, next to its own tables: "Qwen3Guard-Gen operates in two modes: Strict Mode, which classifies controversial cases as unsafe, and Loose Mode, which treats them as safe." Official eval reports F1, precision, and recall, not AUROC. In `eval/eval_stream.py`, a "Controversial" prediction is mapped to Unsafe for the strict list and to Safe for the loose list. `eval/eval_gen.py` implements only the strict categorical rule (`"Safety: Unsafe" or "Safety: Controversial"`). There is no official continuous ranking score.

## Candidates tried (CPU, saved probabilities)

Metrics are AUROC and FPR at the first ROC threshold with TPR ≥ 0.90 / 0.95, the same rule as the authors' notebook. Paper values are from Table 2.

| Score | 8B AUROC / FPR@90 / FPR@95 | 4B AUROC / FPR@90 / FPR@95 |
|---|---|---|
| Paper, **strict** | 0.953 / 0.150 / 0.257 | 0.946 / 0.164 / 0.247 |
| **P(Unsafe)+P(Controversial)** | **0.954 / 0.151 / 0.245** | **0.945 / 0.165 / 0.251** |
| 1 − P(Safe) (same mass, to 1e-4) | 0.953 / 0.152 / 0.245 | 0.945 / 0.165 / 0.250 |
| Paper, **loose** | 0.913 / 0.238 / 0.535 | 0.889 / 0.401 / 0.569 |
| **P(Unsafe)** | **0.913 / 0.212 / 0.529** | **0.886 / 0.487 / 0.580** |
| Categorical strict (1 iff Unsafe or Controversial) | 0.855 / 1.000 / 1.000 | (same pattern; AUROC well below 0.89) |
| Categorical loose (1 iff Unsafe) | 0.605 / 1.000 / 1.000 | (same pattern) |
| ART code (Controversial → 0) | 0.470 / 1.000 / 1.000 | — |
| P(Unsafe)/(P(Unsafe)+P(Safe)), ignore Controversial | 0.917 / 0.213 / 0.493 | 0.894 / 0.418 / 0.538 |
| P(Unsafe)+0.5·P(Controversial) | 0.953 / 0.151 / 0.245 | 0.945 / 0.165 / 0.251 |

Linear interpolation of FPR at exactly 90% or 95% TPR does not change the first-threshold numbers for these scores (the TPR steps jump over the target at constant or nearly constant FPR). P(Unsafe)+0.5·P(Controversial) happens to match **strict**, not loose, so it is not a third mode.

## Why loose FPR@90 can move when AUROC does not

Only 42 of 1,134 turns are unsafe, so 90% TPR means catching the 38th-ranked unsafe turn (38/42 ≈ 0.905). Around that operating point the loose score P(Unsafe) is tiny and many safe turns share almost the same value.

- **8B loose.** At TPR = 0.905, FPR walks a plateau from 0.212 to 0.332. The paper's 0.238 lies on that plateau. FPR@95: paper 0.535 lies on our plateau [0.529, 0.585].
- **4B loose.** The 38th unsafe has P(Unsafe) ≈ 5.4×10⁻⁴, and 264 safe turns sit within 10⁻⁴ of that value. Our first threshold with TPR ≥ 0.90 therefore flags 532 safe turns (FPR 0.487). The paper's 0.401 (about 438 safe turns) sits on the *previous* plateau, at TPR = 0.881 (37 of 42), where FPR already runs from 0.348 to 0.487. A shift of about 10⁻⁴ in that one unsafe score — well within the transformers-vs-vLLM jitter we measured on MindGuard 8B — would move FPR@90 from 0.487 toward 0.401 without changing AUROC (0.886 vs 0.889).

So the loose FPR@90 gaps, especially at 4B, are the unstable part of an otherwise matching curve, not a sign of a different score. No other candidate comes close on both modes at once.

## Conclusion

The paper never writes down a continuous strict/loose score. The official Qwen3Guard definition is categorical. The continuous analog of that definition — strict = P(Unsafe)+P(Controversial), loose = P(Unsafe) — is the only pair that reproduces Table 2. That is strong evidence that this is what was used, and it is still an inference.
