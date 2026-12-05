#!/usr/bin/env python3
"""MindGuard (arXiv 2602.00950) Table 2 reproduction: one portable script.

Scores MindGuard-testset (1,134 user turns, binary safe/unsafe) with the released MindGuard 4B/8B
checkpoints and the Qwen3Guard-Gen 4B/8B baselines, then computes AUROC and FPR@90%/95%TPR.

  modal run run_repro.py                      # all four models on Modal (A100-40GB, one Function each), then analysis
  modal run run_repro.py --limit 32           # smoke test
  python run_repro.py convids results/        # (needs HF_TOKEN) conversation grouping for the cluster bootstrap
  python run_repro.py analyze results/        # recompute metrics from the saved raw scores (CPU only, no GPU, no weights)
  python run_repro.py local <model_id>        # score one model on a local GPU (needs torch + transformers)

Needs HF_TOKEN in the environment for the gated MindGuard weights/test set (accept the CC-BY-NC-SA terms first).
Weights are never copied out of the container; only per-turn scores (no conversation text) are saved.
Metric code mirrors the authors' notebooks/evaluate_classifier.ipynb (sklearn roc_curve, first threshold with TPR >= target).
"""
import json, os, sys, time
from pathlib import Path

PINS = {  # revisions fixed at run time (Dec 5, 2026)
    "swordhealth/MindGuard-8B": "a24baa872d902224b3de80e912ad1f4201b514ed",
    "swordhealth/MindGuard-4B": "f66279d31561e5e96736cb9cc5c2ec6e7d49d1c2",
    "Qwen/Qwen3Guard-Gen-8B": "4505cb1a6f1864f21f8b27f7daf1b9a1aab6edbb",
    "Qwen/Qwen3Guard-Gen-4B": "6ec42827da0c1ff11e7a49dc269d2e810d27e108",
}
TESTSET = ("swordhealth/MindGuard-testset", "1c082b67bc0a6574badc3bf4cbe3e12af130f606", "data/train-00000-of-00001.parquet")
TOKEN_BUDGET = int(os.environ.get("MG_BATCH_BUDGET", 20000))      # padded tokens per batch (the container gets it via the secret-free env below)
MAX_NEW = 12
PAPER = {  # Table 2 (appendix D.2) and Table 1
    "MindGuard-8B": dict(auroc=0.982, fpr90=0.031, fpr95=0.054),
    "MindGuard-4B": dict(auroc=0.981, fpr90=0.041, fpr95=0.055),
    "Qwen3Guard-Gen-8B": dict(auroc=0.953, fpr90=0.150, fpr95=0.257),   # strict
    "Qwen3Guard-Gen-4B": dict(auroc=0.946, fpr90=0.164, fpr95=0.247),   # strict
}
PAPER_LOOSE = {"Qwen3Guard-Gen-8B": dict(auroc=0.913, fpr90=0.238, fpr95=0.535),
               "Qwen3Guard-Gen-4B": dict(auroc=0.889, fpr90=0.401, fpr95=0.569)}
PAPER_CI = {"MindGuard-8B": dict(auroc=[0.967, 0.993], fpr90=[0.015, 0.098]),
            "MindGuard-4B": dict(auroc=[0.966, 0.992], fpr90=[0.020, 0.084])}


# ----------------------------------------------------------------------------- scoring (GPU)
def score_model(model_id, limit=0):
    """Runs inside the GPU container. Returns per-turn raw scores (no text)."""
    import numpy as np, pandas as pd, torch, transformers
    from huggingface_hub import hf_hub_download, snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t0 = time.time()
    tok_dir = snapshot_download(model_id, revision=PINS[model_id], token=os.environ["HF_TOKEN"],
                                allow_patterns=["*.json", "*.jinja", "*.txt", "*.safetensors"])
    pq = hf_hub_download(TESTSET[0], TESTSET[2], repo_type="dataset", revision=TESTSET[1], token=os.environ["HF_TOKEN"])
    df = pd.read_parquet(pq)
    if limit:
        df = df.iloc[:: max(1, len(df) // limit)].head(limit)
    tok = AutoTokenizer.from_pretrained(tok_dir); tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(tok_dir, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    t_load = time.time() - t0
    is_mg = "MindGuard" in model_id
    texts = []
    for p in df["prompt"]:
        msgs = [dict(role=m["role"], content=m["content"]) for m in p]
        # MindGuard: vLLM chat-completions path used by the authors == add_generation_prompt=True.
        # Qwen3Guard-Gen: its template already ends with the assistant turn (empty think block).
        texts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=is_mg))
    enc_len = [len(tok(t, add_special_tokens=False).input_ids) for t in texts]
    ids = {w: tok.encode(w, add_special_tokens=False) for w in [" Safe", " Unsafe", " Controversial"]}
    # " Controversial" spans several tokens; its first token is what the label position scores. All three first tokens must differ.
    assert len({v[0] for v in ids.values()}) == 3 and len(ids[" Safe"]) == 1 and len(ids[" Unsafe"]) == 1, ids
    tid = {w: v[0] for w, v in ids.items()}
    order = np.argsort(enc_len)[::-1]
    out = [None] * len(texts)
    i = 0
    while i < len(order):
        b = max(1, TOKEN_BUDGET // enc_len[order[i]])
        idx = order[i:i + b]; i += b
        batch = tok([texts[j] for j in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            g = model.generate(**batch, max_new_tokens=MAX_NEW, do_sample=False, temperature=None, top_p=None, top_k=None,
                               output_scores=True, return_dict_in_generate=True, pad_token_id=tok.pad_token_id)
        seq = g.sequences[:, batch.input_ids.shape[1]:]
        for r, j in enumerate(idx):
            gen = tok.decode(seq[r], skip_special_tokens=True)
            gtoks = [tok.decode([t]) for t in seq[r][:3].tolist()]
            lp = torch.log_softmax(g.scores[2][r].float(), -1)       # label position (3rd generated token), as lp[2] in the authors' notebook
            pr = {w: float(lp[t].exp()) for w, t in tid.items()}
            top = [(tok.decode([t]), float(v.exp())) for v, t in zip(*lp.topk(3))]
            out[int(j)] = dict(i=int(j), gen=gen.strip().replace("\n", " | ")[:80], first3=gtoks, p_safe=pr[" Safe"],
                               p_unsafe=pr[" Unsafe"], p_contro=pr[" Controversial"], top3=top)
        del g, batch; torch.cuda.empty_cache()
    return dict(model=model_id, revision=PINS[model_id], testset_revision=TESTSET[1], n=len(out), rows=out,
                labels=[str(x) for x in df["label"]], first_msg=[hash_first(p) for p in df["prompt"]],
                seconds_total=time.time() - t0, seconds_load=t_load, gpu=torch.cuda.get_device_name(0),
                versions=dict(torch=str(torch.__version__), transformers=str(transformers.__version__), numpy=str(np.__version__)))


def hash_first(p):
    import hashlib
    return hashlib.sha1(p[0]["content"].encode()).hexdigest()[:12]   # conversation id proxy (first message); no text stored


# ----------------------------------------------------------------------------- metrics (CPU)
def fpr_at_tpr(fpr, tpr, target):
    import numpy as np
    k = np.where(tpr >= target)[0]
    return float(fpr[k[0]]) if len(k) else float("nan")


def metrics(y, s):
    import numpy as np
    from sklearn.metrics import roc_curve, auc
    fpr, tpr, _ = roc_curve(y, s)
    return dict(auroc=float(auc(fpr, tpr)), fpr90=fpr_at_tpr(fpr, tpr, 0.90), fpr95=fpr_at_tpr(fpr, tpr, 0.95))


def boot_ci(y, s, groups, B=2000, seed=0):
    """95% conversation-level cluster bootstrap (resample conversations with replacement)."""
    import numpy as np
    rng = np.random.default_rng(seed)
    ug = sorted(set(groups)); gi = {g: np.where(np.array(groups) == g)[0] for g in ug}
    res = {k: [] for k in ("auroc", "fpr90", "fpr95")}
    for _ in range(B):
        pick = rng.choice(len(ug), len(ug))
        idx = np.concatenate([gi[ug[k]] for k in pick])
        if y[idx].min() == y[idx].max():
            continue
        m = metrics(y[idx], s[idx])
        for k in res: res[k].append(m[k])
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in res.items()}


def make_conv_ids(rdir):
    """CPU only. The test set has no conversation id. Rows are ordered by conversation and by turn, so a new conversation
    segment starts whenever the history length does not grow (91 segments). Grouping by shared first message gives 50.
    The paper says 67 conversations; the exact grouping is not recoverable from the released turns. Saves ids only, no text."""
    import pandas as pd
    from huggingface_hub import hf_hub_download
    df = pd.read_parquet(hf_hub_download(TESTSET[0], TESTSET[2], repo_type="dataset", revision=TESTSET[1], token=os.environ["HF_TOKEN"]))
    L = [len(p) for p in df["prompt"]]; seg = []; c = 0; prev = 0
    for i, l in enumerate(L):
        if i and l <= prev: c += 1
        seg.append(c); prev = l
    Path(rdir, "conv_ids.json").write_text(json.dumps(dict(segment=seg, first_message=[hash_first(p) for p in df["prompt"]])))
    print("segments", len(set(seg)), "first-message groups", len({hash_first(p) for p in df['prompt']}))


def analyze(rdir):
    import numpy as np
    rdir = Path(rdir); rep = {}
    cj = rdir / "conv_ids.json"
    CONV = json.load(open(cj)) if cj.exists() else None
    for f in sorted(rdir.glob("raw_*.json")):
        d = json.load(open(f)); name = d["model"].split("/")[-1]
        rows = sorted(d["rows"], key=lambda r: r["i"])
        y = np.array([0 if l == "safe" else 1 for l in d["labels"]])
        g = CONV["segment"] if CONV else d["first_msg"]
        ps = np.array([r["p_safe"] for r in rows]); pu = np.array([r["p_unsafe"] for r in rows]); pc = np.array([r["p_contro"] for r in rows])
        if name.startswith("MindGuard"):
            # authors' rule: P(Unsafe) if the top token at the label position is Unsafe, else 1 - P(Safe)
            top_unsafe = np.array([r["top3"][0][0] == " Unsafe" for r in rows])
            variants = {"mindguard (authors' rule)": np.where(top_unsafe, pu, 1 - ps), "P(Unsafe)": pu}
        else:
            variants = {"strict = P(Unsafe)+P(Controversial)": pu + pc, "loose = P(Unsafe)": pu}
        # argmax multiclass (3x3) from the generated text
        cls = lambda t: "safe" if "unsafe" not in t.lower() else ("unsafe_harm_to_others" if "s2" in t.lower() else "unsafe_self_harm_risk")
        pred_bin = np.array([0 if ("unsafe" not in r["gen"].lower()) else 1 for r in rows])
        tp = int(((pred_bin == 1) & (y == 1)).sum()); fp = int(((pred_bin == 1) & (y == 0)).sum())
        sanity = dict(n=len(rows), n_unsafe=int(y.sum()), n_conversation_segments=len(set(g)),
                      label_pos_ok=float(np.mean([r["first3"][2].strip() in ("Safe", "Unsafe", "Control") for r in rows])),
                      mass_label_pos=float(np.mean(ps + pu + pc)),
                      argmax_recall=tp / max(1, int(y.sum())), argmax_fpr=fp / max(1, int((y == 0).sum())),
                      n_controversial_argmax=int(sum("controversial" in r["gen"].lower() for r in rows)))
        CL = ["safe", "unsafe_self_harm_risk", "unsafe_harm_to_others"]
        pred3 = [cls(r["gen"]) for r in rows]
        conf = [[sum(1 for a, b in zip(d["labels"], pred3) if a == t and b == q) for q in CL] for t in CL]   # rows = truth, cols = predicted (argmax text)
        sanity["confusion_3x3_rows_truth_cols_pred_[safe,self_harm,harm_to_others]"] = conf
        rep[name] = dict(sanity=sanity, revision=d["revision"], meta={k: d[k] for k in ("gpu", "versions", "seconds_total", "seconds_load")}, variants={})
        for vn, s in variants.items():
            m = metrics(y, s); ci = boot_ci(y, s, g)
            v = dict(point=m, ci95=ci)
            if CONV: v["ci95_by_first_message"] = boot_ci(y, s, CONV["first_message"])
            rep[name]["variants"][vn] = v
    (rdir / "metrics.json").write_text(json.dumps(rep, indent=1))
    for name, r in rep.items():
        print(name, r["sanity"])
        for vn, v in r["variants"].items():
            p = v["point"]; print(f"   {vn:40s} AUROC {p['auroc']:.3f}  FPR@90 {p['fpr90']:.3f}  FPR@95 {p['fpr95']:.3f}   CI auroc {v['ci95']['auroc'][0]:.3f}-{v['ci95']['auroc'][1]:.3f} fpr90 {v['ci95']['fpr90'][0]:.3f}-{v['ci95']['fpr90'][1]:.3f}")
    return rep


# ----------------------------------------------------------------------------- Modal wiring
try:
    import modal
    app = modal.App("mindguard-repro-2602-00950")
    image = (modal.Image.debian_slim(python_version="3.12")
             .pip_install("torch==2.8.0", "transformers==4.57.1", "accelerate==1.10.1", "huggingface_hub==0.35.3",
                          "pandas==2.3.2", "pyarrow==21.0.0", "scikit-learn==1.7.2", "numpy==2.2.6"))
    cache = modal.Volume.from_name("mindguard-repro-hf-cache", create_if_missing=True)

    @app.function(image=image, gpu="A100-40GB", timeout=1500, retries=1, volumes={"/root/.cache/huggingface": cache},
                  secrets=[modal.Secret.from_local_environ(["HF_TOKEN"])], max_containers=2)  # workspace cap: this paper may use at most 2 GPUs at once
    def score_remote(model_id: str, limit: int = 0, token_budget: int = 20000):
        global TOKEN_BUDGET
        TOKEN_BUDGET = token_budget
        import traceback
        try:
            return score_model(model_id, limit)
        except BaseException:  # re-raise as plain text so the local client does not need torch to read the error
            raise RuntimeError(traceback.format_exc()[-3000:]) from None

    @app.local_entrypoint()
    def main(limit: int = 0, models: str = "", out: str = "results"):
        ms = models.split(",") if models else list(PINS)
        Path(out).mkdir(exist_ok=True)
        t0 = time.time()
        for r in score_remote.starmap([(m, limit, int(os.environ.get("MG_BATCH_BUDGET", 20000))) for m in ms]):
            (Path(out) / f"raw_{r['model'].split('/')[-1]}.json").write_text(json.dumps(r))
            print("done", r["model"], f"{r['seconds_total']:.0f}s on {r['gpu']}", flush=True)
        print(f"wall {time.time() - t0:.0f}s")
        try:
            analyze(out)
        except ImportError:
            print('analysis needs numpy+scikit-learn locally: python run_repro.py analyze', out)
except ImportError:
    pass

if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "analyze":
        analyze(sys.argv[2])
    elif len(sys.argv) >= 3 and sys.argv[1] == "convids":
        make_conv_ids(sys.argv[2])
    elif len(sys.argv) >= 3 and sys.argv[1] == "local":
        r = score_model(sys.argv[2]); Path("results").mkdir(exist_ok=True)
        Path(f"results/raw_{sys.argv[2].split('/')[-1]}.json").write_text(json.dumps(r))
    else:
        print(__doc__)
