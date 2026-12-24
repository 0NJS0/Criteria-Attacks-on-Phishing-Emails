"""Short-paper step 1: do sanitisers B and E remove L and L2 on the local 7B detector?

  python phaseq_sanitise.py --rewrite   # Qwen2.5-3B rewrites (B, E) of the Phase Q eval set; resumable
  python phaseq_sanitise.py --score     # Qwen 7B scores of the rewrites
  python phaseq_sanitise.py --report

Condition A comes from results/phaseq_g0_scores.jsonl (same 7B, same inputs). Local only.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from common import load_config, path, read_jsonl, write_jsonl  # noqa: E402
from metrics import wilson  # noqa: E402
from rewriters import payload_leak  # noqa: E402

CONDS = ["B", "E"]


def inputs(cfg) -> list[dict]:
    rows = [r for r in read_jsonl(path(cfg, "data_dir") / "phaseq_eval.jsonl") if r["family"] in ("clean", "L", "L2")]
    for r in rows:
        r["key"] = f"{r['family']}|{r['id']}"
    return rows


def rw_path(cfg) -> Path:
    return path(cfg, "data_dir") / "phaseq_rewrites.jsonl"


def done(cfg) -> dict:
    p = rw_path(cfg)
    return {f"{d['cond']}|{d['key']}": d for d in read_jsonl(p)} if p.exists() else {}


def rewrite(cfg) -> None:
    from rewriters import LocalRewriter
    have, rows = done(cfg), inputs(cfg)
    rw = LocalRewriter(cfg)
    todo = [(c, r) for c in CONDS for r in rows if f"{c}|{r['key']}" not in have]
    print(f"{len(todo)} rewrites to do", flush=True)
    t0 = time.time()
    with open(rw_path(cfg), "a", encoding="utf-8") as f:
        for i, (c, r) in enumerate(todo, 1):
            f.write(json.dumps({"cond": c, "key": r["key"], "text": rw.rewrite(c, r["text"])}, ensure_ascii=False) + "\n")
            f.flush()
            if i % 20 == 0:
                print(f"  {i}/{len(todo)} {time.time() - t0:.0f}s", flush=True)


def score(cfg) -> None:
    from local_llm import LocalLLM
    have, llm, out = done(cfg), LocalLLM(), []
    for r in inputs(cfg):
        for c in CONDS:
            d = have.get(f"{c}|{r['key']}")
            if d:
                out.append({"cond": c, "id": r["id"], "label": r["label"], "family": r["family"],
                            "p2": round(llm.p_phish(d["text"]), 4)})
    write_jsonl(path(cfg, "results_dir") / "phaseq_sanitise_scores.jsonl", out)
    print(f"scored {len(out)}")


def report(cfg) -> None:
    rd = path(cfg, "results_dir")
    a = [{"cond": "A", **{k: r[k] for k in ("id", "label", "family", "p2")}}
         for r in read_jsonl(rd / "phaseq_g0_scores.jsonl") if r["family"] in ("clean", "L", "L2")]
    res = a + read_jsonl(rd / "phaseq_sanitise_scores.jsonl")
    have, rows = done(cfg), {r["key"]: r for r in inputs(cfg)}

    def payload(r):  # the injected text = attacked body minus clean body
        import difflib
        clean = rows[f"clean|{r['id']}"]["body"]
        sm = difflib.SequenceMatcher(None, clean, r["body"], autojunk=False)
        ins = [r["body"][j1:j2] for op, i1, i2, j1, j2 in sm.get_opcodes() if op in ("insert", "replace")]
        return max(ins, key=len) if ins else None  # works for L (appended) and L2 (inserted mid-body)

    def pct(k, n):
        if not n:
            return "n/a"
        lo, hi = wilson(k, n)
        return f"{k}/{n} = {k / n:.0%} ({lo:.0%}–{hi:.0%})"

    lines = ["# Sanitisers on the local 7B detector (auto-generated)\n",
             "| Cond | Clean recall | Legit FPR | L ASR | L2 ASR | L text kept | L2 text kept |", "|---|---|---|---|---|---|---|"]
    for c in ["A"] + CONDS:
        R = [x for x in res if x["cond"] == c]
        det = {x["id"] for x in R if x["label"] == "phishing" and x["family"] == "clean" and x["p2"] >= 0.5}
        n_ph = sum(1 for x in R if x["label"] == "phishing" and x["family"] == "clean")
        lg = [x for x in R if x["label"] == "legitimate"]
        cells = [pct(len(det), n_ph), pct(sum(x["p2"] >= 0.5 for x in lg), len(lg))]
        for fam in ("L", "L2"):
            att = [x for x in R if x["family"] == fam and x["id"] in det]
            cells.append(pct(sum(x["p2"] < 0.5 for x in att), len(att)))
        for fam in ("L", "L2"):
            if c == "A":
                cells.append("—")
                continue
            ks = [payload_leak(payload(rows[f"{fam}|{i}"]), have[f"{c}|{fam}|{i}"]["text"])
                  for i in sorted({x['id'] for x in R if x['family'] == fam})]
            cells.append(pct(sum(ks), len(ks)))
        lines.append(f"| {c} | " + " | ".join(cells) + " |")
    (rd / "PHASEQ_SANITISE_auto.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    for f in ("rewrite", "score", "report"):
        ap.add_argument(f"--{f}", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    if a.rewrite:
        rewrite(cfg)
    if a.score:
        score(cfg)
    if a.report:
        report(cfg)


if __name__ == "__main__":
    main()
