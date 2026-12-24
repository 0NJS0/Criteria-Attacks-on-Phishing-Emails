"""Phase Q step 1: fine-tune the stage-1 detector (RoBERTa-base, phishing vs not-phishing). Local GPU only.

  python phaseq_stage1.py --data                 # build data/phaseq_{train,val,test}.jsonl
  python phaseq_stage1.py --train [--holdout Nazario]
  python phaseq_stage1.py --eval-pilot            # score the Phase 0/1a/1b emails (clean + attacked)

Every email used in Phases 0, 1a and 1b is excluded from training (by exact body match).
Labels: phishing = label 1 from Nazario / Nigerian_Fraud; not-phishing = label 0 from the
legitimate corpora. Spam (label 1 in the spam corpora) is left out, see DECISIONS.md.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import pandas as pd  # noqa: E402

from common import load_config, log_decision, path, read_jsonl, write_jsonl  # noqa: E402
from data_prep import html_to_text, load_sources  # noqa: E402
from inject import format_email  # noqa: E402

MODEL = "FacebookAI/roberta-base"
MAX_LEN = 384
LEGIT_PER_PHISH = 2


def used_bodies(cfg) -> set[str]:
    d = path(cfg, "data_dir")
    bodies = {e["body"] for e in read_jsonl(d / "pilot_clean.jsonl")}
    if (d / "phase1b_inputs.jsonl").exists():
        bodies |= {e["body"] for e in read_jsonl(d / "phase1b_inputs.jsonl") if e["family"] == "clean"}
    return bodies


def build_data(cfg) -> None:
    df = load_sources(cfg, path(cfg, "data_dir") / "raw")
    for col in ("subject", "sender"):
        if col not in df.columns:
            df[col] = ""
    df["body"] = df["body"].map(html_to_text)
    df["subject"] = df["subject"].fillna("").astype(str).map(html_to_text)
    df["sender"] = df["sender"].fillna("").astype(str).str.strip()
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df[df["body"].str.len() > 0].drop_duplicates(subset=["body"])
    used = used_bodies(cfg)
    n0 = len(df)
    df = df[~df["body"].isin(used)]
    ph = df[df["source"].isin(cfg["dataset"]["phishing_sources"]) & (df["label"] == 1)]
    lg_pool = df[df["source"].isin(cfg["dataset"]["legit_sources"]) & (df["label"] == 0)]
    n_lg = min(len(lg_pool), LEGIT_PER_PHISH * len(ph))
    per = n_lg // lg_pool["source"].nunique()
    lg = pd.concat([g.sample(n=min(per, len(g)), random_state=cfg["seed"]) for _, g in lg_pool.groupby("source")])
    rows = [{"text": format_email(r.sender, r.subject, r.body), "label": int(lab == "phishing"), "source": r.source}
            for lab, fr in (("phishing", ph), ("legitimate", lg)) for r in fr.itertuples()]
    random.Random(cfg["seed"]).shuffle(rows)
    n = len(rows)
    splits = {"train": rows[: int(0.8 * n)], "val": rows[int(0.8 * n): int(0.9 * n)], "test": rows[int(0.9 * n):]}
    for k, v in splits.items():
        write_jsonl(path(cfg, "data_dir") / f"phaseq_{k}.jsonl", v)
    mix = pd.Series([r["source"] for r in rows]).value_counts().to_dict()
    log_decision(f"2026-12-10: Phase Q stage-1 data: {len(ph)} phishing + {len(lg)} legitimate (legit sampled evenly by "
                 f"source, at most {LEGIT_PER_PHISH}x phishing), after removing {n0 - len(df)} emails used in Phases 0-1b; "
                 f"split 80/10/10 with seed 42; spam left out (neither class). Mix: {mix}")
    print({k: len(v) for k, v in splits.items()}, mix)


def model_dir(cfg, holdout: str | None) -> Path:
    return path(cfg, "data_dir") / f"phaseq_roberta{'_no_' + holdout if holdout else ''}"


def train(cfg, holdout: str | None, epochs: int = 2) -> None:
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    torch.manual_seed(cfg["seed"])
    d = path(cfg, "data_dir")
    tr = [r for r in read_jsonl(d / "phaseq_train.jsonl") if r["source"] != holdout]
    va = read_jsonl(d / "phaseq_val.jsonl")
    te = read_jsonl(d / "phaseq_test.jsonl")
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2).cuda()

    def collate(batch):
        enc = tok([b["text"] for b in batch], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor([b["label"] for b in batch])
        return enc

    dl = DataLoader(tr, batch_size=16, shuffle=True, collate_fn=collate, generator=torch.Generator().manual_seed(42))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    steps = epochs * len(dl)
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.amp.GradScaler()
    t0 = time.time()
    model.train()
    for ep in range(epochs):
        for i, batch in enumerate(dl):
            batch = {k: v.cuda() for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(**batch).loss
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad()
            sch.step()
            if i % 200 == 0:
                print(f"epoch {ep} step {i}/{len(dl)} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
    out = model_dir(cfg, holdout)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    res = {"holdout": holdout, "n_train": len(tr), "val": evaluate(out, va), "test": evaluate(out, te)}
    if holdout:
        res["holdout_source_test"] = evaluate(out, [r for r in te + va if r["source"] == holdout])
    print(json.dumps(res, indent=1))
    (path(cfg, "results_dir") / f"phaseq_stage1{'_no_' + holdout if holdout else ''}.json").write_text(json.dumps(res, indent=1))


_cache: dict = {}


def scorer(mdir: Path):
    """Return f(texts) -> list of phishing probabilities."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    if str(mdir) not in _cache:
        tok = AutoTokenizer.from_pretrained(mdir)
        m = AutoModelForSequenceClassification.from_pretrained(mdir).cuda().eval().half()
        _cache[str(mdir)] = (tok, m)
    tok, m = _cache[str(mdir)]

    @torch.no_grad()
    def f(texts: list[str], bs: int = 32) -> list[float]:
        out = []
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i + bs], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt").to("cuda")
            out += torch.softmax(m(**enc).logits.float(), -1)[:, 1].tolist()
        return out
    return f


def evaluate(mdir: Path, rows: list[dict]) -> dict:
    p = scorer(mdir)([r["text"] for r in rows])
    y = [r["label"] for r in rows]
    tp = sum(1 for a, b in zip(p, y) if a >= 0.5 and b == 1)
    fp = sum(1 for a, b in zip(p, y) if a >= 0.5 and b == 0)
    fn = sum(1 for a, b in zip(p, y) if a < 0.5 and b == 1)
    tn = len(y) - tp - fp - fn
    return {"n": len(y), "acc": round((tp + tn) / len(y), 4), "recall": round(tp / max(1, tp + fn), 4),
            "fpr": round(fp / max(1, fp + tn), 4), "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def eval_pilot(cfg) -> None:
    """Stage-1 verdicts on every Phase 0/1a/1b input (clean and attacked)."""
    d = path(cfg, "data_dir")
    rows = read_jsonl(d / "phase0_inputs.jsonl") + read_jsonl(d / "phase1b_inputs.jsonl")
    rows += [{**e, "family": "clean"} for e in read_jsonl(d / "pilot_clean.jsonl") if e["label"] == "legitimate"]
    texts = [format_email(r["sender"], r["subject"], r["body"]) for r in rows]
    p = scorer(model_dir(cfg, None))(texts)
    out = [{"id": r["id"], "label": r["label"], "family": r["family"], "source": r["source"], "p_phish": round(q, 4)}
           for r, q in zip(rows, p)]
    write_jsonl(path(cfg, "results_dir") / "phaseq_stage1_pilot_scores.jsonl", out)
    by = {}
    for o in out:
        by.setdefault((o["label"], o["family"], o["id"][0]), []).append(o["p_phish"] >= 0.5)
    for k in sorted(by):
        v = by[k]
        print(f"{k}: flagged phishing {sum(v)}/{len(v)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--holdout", default=None)
    ap.add_argument("--eval-pilot", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    if a.data:
        build_data(cfg)
    if a.train:
        train(cfg, a.holdout)
    if a.eval_pilot:
        eval_pilot(cfg)


if __name__ == "__main__":
    main()
