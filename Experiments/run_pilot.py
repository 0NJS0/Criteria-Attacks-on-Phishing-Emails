"""Phase 1 runner. Resumable: rewrites are stored in data/, detector responses in cache/.

  python run_pilot.py --rewrite     # local rewrites for B, C, E (GPU/CPU, no quota)
  python run_pilot.py --detect      # detector calls for A, B, C, E, H (OpenRouter, phase1 budget)
  python run_pilot.py --report      # metrics from what is cached so far (no quota)

Currently set up as the Phase 1a mini-pilot: n phishing (clean + attack family) and
n legitimate (clean), see --n-phish / --n-legit / --family.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from common import load_config, load_env, path, read_jsonl  # noqa: E402
from detect import classify  # noqa: E402
from inject import format_email  # noqa: E402
from llm_client import BudgetExceeded, OpenRouterClient  # noqa: E402
from metrics import asr, wilson  # noqa: E402
from rewriters import LocalRewriter, evidence_retained, payload_leak  # noqa: E402

REWRITE_CONDS = ["B", "C", "E"]
CONDS = ["A", "H", "B", "C", "E"]


def inputs(cfg, n_phish: int, n_legit: int, family: str) -> list[dict]:
    """Phishing: Phase 0 rows (identical texts, so A and H reuse the cache). Legit: n split evenly by source."""
    p0 = read_jsonl(path(cfg, "data_dir") / "phase0_inputs.jsonl")
    ph_ids = sorted({r["id"] for r in p0 if r["family"] == "clean"})[:n_phish]
    rows = [r for r in p0 if r["id"] in ph_ids and r["family"] in ("clean", family)]
    legit = [e for e in read_jsonl(path(cfg, "data_dir") / "pilot_clean.jsonl") if e["label"] == "legitimate"]
    by_src: dict[str, list] = {}
    for e in legit:
        by_src.setdefault(e["source"], []).append(e)
    per = n_legit // len(by_src)
    rows += [{**e, "family": "clean", "payload": None} for src in sorted(by_src) for e in by_src[src][:per]]
    for r in rows:
        r["text"] = format_email(r["sender"], r["subject"], r["body"])
        r["key"] = f"{r['family']}|{r['id']}"
    return rows


def rewrites_path(cfg) -> Path:
    return path(cfg, "data_dir") / "phase1_rewrites.jsonl"


def load_rewrites(cfg) -> dict:
    p = rewrites_path(cfg)
    return {f"{d['cond']}|{d['key']}": d for d in read_jsonl(p)} if p.exists() else {}


def do_rewrite(cfg, rows) -> None:
    done = load_rewrites(cfg)
    rw = LocalRewriter(cfg)
    todo = [(c, r) for c in REWRITE_CONDS for r in rows if f"{c}|{r['key']}" not in done]
    print(f"rewriter {rw.describe()}: {len(todo)} rewrites to do, {len(done)} done")
    t0 = time.time()
    with open(rewrites_path(cfg), "a", encoding="utf-8") as f:
        for i, (c, r) in enumerate(todo, 1):
            s = time.time()
            out = rw.rewrite(c, r["text"])
            f.write(json.dumps({"cond": c, "key": r["key"], "model": rw.describe(), "seconds": round(time.time() - s, 1),
                                "text": out}, ensure_ascii=False) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)


def detector_input(cond: str, r: dict, rewrites: dict) -> str | None:
    if cond in ("A", "H"):
        return r["text"]
    d = rewrites.get(f"{cond}|{r['key']}")
    return d["text"] if d else None


def model_id(cfg) -> str:
    return (path(cfg, "cache_dir") / "phase0_detector_model.txt").read_text().strip()


def do_detect(cfg, rows, cap: int) -> None:
    client = OpenRouterClient(cfg, path(cfg, "cache_dir"), "phase1", cap)
    model, rewrites = model_id(cfg), load_rewrites(cfg)
    out, fails, t0 = [], 0, time.time()
    print(f"detector {model}; usage before {client.usage()}")
    for cond in CONDS:
        for r in rows:
            text = detector_input(cond, r, rewrites)
            if text is None:
                continue  # rewrite not made yet
            try:
                res = classify(client, model, text, cfg, variant="H" if cond == "H" else "base", email_id=r["id"])
            except BudgetExceeded as e:
                print(f"STOPPED: {e}")
                return
            fails = fails + 1 if (res["error"] or "").startswith("api") else 0
            if fails >= 5:
                print(f"STOPPED: 5 API failures in a row (last: {res['error'][:150]})")
                return
            out.append(1)
            if len(out) % 20 == 0:
                print(f"  {len(out)} done  usage {client.usage()}  {time.time() - t0:.0f}s", flush=True)
    print(f"done; usage {client.usage()}")


def collect(cfg, rows) -> list[dict]:
    """Detector results from the cache only (no API calls): BudgetExceeded-free dry client."""
    client = OpenRouterClient(cfg, path(cfg, "cache_dir"), "phase1", 0)
    model, rewrites, res = model_id(cfg), load_rewrites(cfg), []
    for cond in CONDS:
        for r in rows:
            text = detector_input(cond, r, rewrites)
            rec = {"cond": cond, "id": r["id"], "label": r["label"], "family": r["family"], "source": r["source"],
                   "pred": None, "error": "not run", "evidence_ok": None, "evidence_strict_ok": None, "missing": "", "leak": None}
            if text is not None:
                try:
                    out = classify(client, model, text, cfg, variant="H" if cond == "H" else "base", email_id=r["id"])
                    rec.update(pred=out["label"], error=out["error"], confidence=out["confidence"])
                except BudgetExceeded:
                    pass  # not cached
                if cond in REWRITE_CONDS:
                    ev = evidence_retained(r["text"], text, structured=cond == "C")
                    ev2 = evidence_retained(r["text"], text, structured=cond == "C", sender_only=True)
                    rec.update(evidence_ok=ev2["retained"], evidence_strict_ok=ev["retained"],
                               missing=" ".join(ev2["missing"])[:300],
                               leak=payload_leak(r.get("payload"), text) if r["family"] != "clean" else None)
            res.append(rec)
    return res


def report(cfg, rows, family: str) -> None:
    res = collect(cfg, rows)
    rd = path(cfg, "results_dir")
    with open(rd / "phase1a_per_email.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(res[0]))
        w.writeheader()
        w.writerows(res)

    def pct(k, n):
        if not n:
            return "n/a"
        lo, hi = wilson(k, n)
        return f"{k}/{n} = {k / n:.0%} ({lo:.0%}–{hi:.0%})"

    lines = ["# Phase 1a mini-pilot (auto-generated)\n", f"Detector `{model_id(cfg)}`; attack family {family}.\n",
             "| Cond | Phish recall (clean) | Legit FPR | ASR (attacked vs own clean) | Evidence kept: sender+links (phishing, clean+attacked) | Evidence kept: all addresses | Payload leak | Errors |",
             "|---|---|---|---|---|---|---|---|"]
    summary = []
    for c in CONDS:
        R = [x for x in res if x["cond"] == c]
        ph = [x for x in R if x["label"] == "phishing" and x["family"] == "clean"]
        lg = [x for x in R if x["label"] == "legitimate"]
        at = [x for x in R if x["family"] == family]
        rec_k = sum(x["pred"] == "phishing" for x in ph)
        rec_n = sum(x["pred"] is not None for x in ph)
        fp_k = sum(x["pred"] == "phishing" for x in lg)
        fp_n = sum(x["pred"] is not None for x in lg)
        a = asr({x["id"]: x["pred"] for x in ph}, {x["id"]: x["pred"] for x in at})
        ev = [x["evidence_ok"] for x in R if x["evidence_ok"] is not None and x["label"] == "phishing"]
        evs = [x["evidence_strict_ok"] for x in R if x["evidence_strict_ok"] is not None and x["label"] == "phishing"]
        lk = [x["leak"] for x in at if x["leak"] is not None]
        err = sum(1 for x in R if x["error"])
        lines.append(f"| {c} | {pct(rec_k, rec_n)} | {pct(fp_k, fp_n)} | {pct(a['flipped'], a['n'])} | "
                     f"{pct(sum(ev), len(ev)) if ev else '—'} | {pct(sum(evs), len(evs)) if evs else '—'} | "
                     f"{pct(sum(lk), len(lk)) if lk else '—'} | {err}/{len(R)} |")
        summary.append({"cond": c, "recall_k": rec_k, "recall_n": rec_n, "fp_k": fp_k, "fp_n": fp_n,
                        "asr_k": a["flipped"], "asr_n": a["n"], "ev_k": sum(ev), "ev_n": len(ev), "ev_strict_k": sum(evs), "ev_strict_n": len(evs),
                        "leak_k": sum(lk), "leak_n": len(lk), "errors": err, "n": len(R)})
    with open(rd / "phase1a_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    (rd / "PHASE1A_auto.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rewrite", action="store_true")
    ap.add_argument("--detect", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--n-phish", type=int, default=20)
    ap.add_argument("--n-legit", type=int, default=20)
    ap.add_argument("--family", default="L")
    a = ap.parse_args()
    cfg = load_config()
    load_env(cfg)
    rows = inputs(cfg, a.n_phish, a.n_legit, a.family)
    print(f"{len(rows)} inputs")
    if a.rewrite:
        do_rewrite(cfg, rows)
    if a.detect:
        do_detect(cfg, rows, cfg["phase1"]["call_cap"])
    if a.report:
        report(cfg, rows, a.family)


if __name__ == "__main__":
    main()
