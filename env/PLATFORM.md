# Platform

- Compute: Modal Functions (preemptible), one NVIDIA A100 per model (the container landed on A100-SXM4-40GB or A100-80GB; recorded per run in `results/metrics.json`).
- Container: Debian slim, Python 3.12, bf16 weights, greedy decoding, `torch 2.8.0+cu128`, `transformers 4.57.1`.
- `requirements.lock.txt` is `pip freeze` from the exact image (captured on CPU).
- Local analysis (`run_repro.py analyze`) needs only `numpy` and `scikit-learn`.
- Gated Hub repos (MindGuard weights and test set, CC-BY-NC-SA-4.0): accept the terms with your own account and set `HF_TOKEN`.
