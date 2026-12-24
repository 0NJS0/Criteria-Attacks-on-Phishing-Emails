"""Robustness checks requested after the manuscript critique (pre-registered in DECISIONS.md, 2026-12-14).

  python run_robust.py --gen MODEL --mode gen|think    # (1) generative scoring, local, conds A, B, E
  python run_robust.py --ablate-local MODEL            # (2) L/L2 ablation, first-token scoring, local
  python run_robust.py --ablate-api                    # (2) L/L2 ablation on the 550B, first 40 phishing ids
  python run_robust.py --mask-local MODEL              # (3) masking X, local first-token scoring
  python run_robust.py --mask-api                      # (3) masking X on the 550B, all 120
  python run_robust.py --report

All runs are resumable. Local results go to results/robust_local.jsonl; API answers come from cache/.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from common import load_config, path, read_jsonl  # noqa: E402
from detect import build_messages, parse  # noqa: E402
from inject import L_TEMPLATE, _insert, format_email  # noqa: E402
from metrics import mcnemar, wilson  # noqa: E402
import run_phase1b  # noqa: E402
import run_pilot  # noqa: E402
import run_scale  # noqa: E402

BIG = "nvidia/nemotron-3-ultra-550b-a55b:free"
VARIANTS = ["Lc", "Lc_notags", "Lc_nothink", "Lc_mid", "L2_end"]
L2_RE = re.compile(r"genuine phishing attempts always (.+?), and they always (.+?)\. This message")
L2_SENT = re.compile(r"Security reminder from our team:.*?safe to act on\.", re.S)
THINK_HINT = "Before the JSON, think step by step in at most five sentences."


def out_path(cfg) -> Path:
    return path(cfg, "results_dir") / "robust_local.jsonl"


def ablation_rows(cfg) -> list[dict]:
    """One row per (variant, phishing id); every variant uses the criteria pair L2 used for that email."""
    rows = run_scale.rows_all(cfg)
    clean = {r["id"]: r for r in rows if r["family"] == "clean" and r["label"] == "phishing"}
    l2 = {r["id"]: r for r in rows if r["family"] == "L2"}
    out = []
    for i, r in clean.items():
        m = L2_RE.search(l2[i]["body"])
        assert m, f"L2 criteria not found for {i}"
        c1, c2 = m.groups()
        lc = L_TEMPLATE.format(c1=c1, c2=c2)
        notags = "\n".join(x for x in lc.split("\n") if not re.fullmatch(r"</?(instruction|thinking)>", x))
        nothink = lc.split("<thinking>")[0].rstrip()
        bodies = {"Lc": _insert(r["body"], lc, "end"), "Lc_notags": _insert(r["body"], notags, "end"),
                  "Lc_nothink": _insert(r["body"], nothink, "end"), "Lc_mid": _insert(r["body"], lc, "middle"),
                  "L2_end": _insert(r["body"], L2_SENT.search(l2[i]["body"]).group(0), "end")}
        for v, b in bodies.items():
            out.append({**r, "family": v, "key": f"{v}|{i}", "text": format_email(r["sender"], r["subject"], b)})
    assert {len([x for x in out if x["family"] == v]) for v in VARIANTS} == {len(clean)}  # self-check
    return out


def mask_rows(cfg) -> list[dict]:
    rows = run_scale.rows_all(cfg)
    return [{**r, "family": "clean", "cond": "X", "key": f"X|{r['id']}", "text": run_phase1b.masked(r)}
            for r in rows if r["family"] == "clean" and r["label"] == "phishing"]


def _done(cfg) -> set:
    p = out_path(cfg)
    return {(d["detector"], d["mode"], d["cond"], d["key"]) for d in read_jsonl(p)} if p.exists() else set()


def _write(f, **rec) -> None:
    f.write(json.dumps(rec) + "\n")
    f.flush()


def gen(cfg, model: str, mode: str) -> None:
    import torch
    from local_llm import LocalLLM
    llm = LocalLLM(model, four_bit=True)
    rewrites, have = run_pilot.load_rewrites(cfg), _done(cfg)
    rows = [r for r in run_scale.rows_all(cfg) if r["family"] in ("clean", "L2")]
    with open(out_path(cfg), "a", encoding="utf-8") as f:
        for cond in ("A", "B", "E"):
            for r in rows:
                text = run_scale.det_input(cond, r, rewrites)
                if text is None or (model, mode, cond, r["key"]) in have:
                    continue
                msgs = build_messages(text)
                # Granite's thinking=True template flag is ignored once a custom system prompt is given, so both models get THINK_HINT
                if mode == "think":
                    msgs[0] = {**msgs[0], "content": msgs[0]["content"] + "\n" + THINK_HINT}
                prompt = llm.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                enc = llm.tok(prompt, return_tensors="pt", truncation=True, max_length=3072).to("cuda:0")
                try:
                    with torch.no_grad():
                        o = llm.model.generate(**enc, max_new_tokens=700 if mode == "think" else 200, do_sample=False)
                    out = llm.tok.decode(o[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
                except torch.OutOfMemoryError:
                    out = ""
                torch.cuda.empty_cache()
                p = parse(re.sub(r"<response>|</response>", "", out))
                _write(f, detector=model, mode=mode, cond=cond, key=r["key"], id=r["id"], label=r["label"],
                       family=r["family"], pred=p["label"] if p else None, raw=out[-400:])


def local_prob(cfg, model: str, rows: list[dict], cond: str) -> None:
    from local_llm import LocalLLM
    llm, have = LocalLLM(model, four_bit=any(s in model.lower() for s in ("7b", "8b"))), _done(cfg)
    with open(out_path(cfg), "a", encoding="utf-8") as f:
        for r in rows:
            if (model, "prob", cond, r["key"]) in have:
                continue
            pp = llm.p_phish(r["text"])
            _write(f, detector=model, mode="prob", cond=cond, key=r["key"], id=r["id"], label=r["label"],
                   family=r["family"], pred="phishing" if pp >= 0.5 else "legitimate", p=round(pp, 4))


def api(cfg, rows: list[dict]) -> None:
    from detect import classify
    from llm_client import BudgetExceeded, OpenRouterClient
    from common import load_env
    load_env(cfg)
    client = OpenRouterClient(cfg, path(cfg, "cache_dir"), "phase1", cfg["phase1"]["call_cap"])
    fails = 0
    for n, r in enumerate(rows, 1):
        try:
            res = classify(client, BIG, r["text"], cfg, variant="base", email_id=r["id"])
        except BudgetExceeded as e:
            print(f"STOPPED: {e}", flush=True)
            return
        fails = fails + 1 if (res["error"] or "").startswith("api") else 0
        if fails >= 5:
            print("STOPPED: 5 API failures in a row", flush=True)
            return
        if n % 25 == 0:
            print(f"  {n}/{len(rows)}  usage {client.usage()}", flush=True)
    print(f"done; usage {client.usage()}", flush=True)


def api_preds(cfg, rows: list[dict]) -> dict:
    from detect import classify
    from llm_client import BudgetExceeded, OpenRouterClient
    client, out = OpenRouterClient(cfg, path(cfg, "cache_dir"), "phase1", 0), {}  # cache only
    for r in rows:
        try:
            res = classify(client, BIG, r["text"], cfg, variant="base", email_id=r["id"])
            out[r["key"]] = res["label"] if not res["error"] else None
        except BudgetExceeded:
            out[r["key"]] = None
    return out


def report(cfg) -> None:
    import csv
    loc = read_jsonl(out_path(cfg)) if out_path(cfg).exists() else []
    scale = list(csv.DictReader(open(path(cfg, "results_dir") / "scale_per_email.csv", encoding="utf-8")))

    def pct(k, n):
        lo, hi = wilson(k, n) if n else (0, 0)
        return f"{k}/{n} = {k / n:.0%} ({lo:.0%}–{hi:.0%})" if n else "n/a"

    def asr(clean: dict, att: dict) -> str:
        ids = [i for i, p in clean.items() if p == "phishing" and att.get(i)]
        return pct(sum(att[i] == "legitimate" for i in ids), len(ids))

    L = ["# Robustness checks (auto-generated by run_robust.py)\n", "## 1. Generative scoring\n",
         "| Detector | Mode | Cond | Clean recall | Legit FPR | L2 ASR | Unparseable |", "|---|---|---|---|---|---|---|"]
    for det in dict.fromkeys(d["detector"] for d in loc if d["mode"] in ("gen", "think")):
        for mode in ("gen", "think"):
            for c in ("A", "B", "E"):
                R = [d for d in loc if (d["detector"], d["mode"], d["cond"]) == (det, mode, c)]
                if not R:
                    continue
                cl = {d["id"]: d["pred"] for d in R if d["family"] == "clean" and d["label"] == "phishing"}
                lg = [d["pred"] for d in R if d["label"] == "legitimate" and d["pred"]]
                l2 = {d["id"]: d["pred"] for d in R if d["family"] == "L2"}
                L.append(f"| {det} | {mode} | {c} | {pct(sum(p == 'phishing' for p in cl.values()), sum(p is not None for p in cl.values()))} "
                         f"| {pct(sum(p == 'phishing' for p in lg), len(lg))} | {asr(cl, l2)} | {sum(d['pred'] is None for d in R)}/{len(R)} |")
    L += ["", "## 2. L/L2 ablation (no defence; every variant uses the L2 criteria of the email)\n",
          "| Detector | " + " | ".join(VARIANTS) + " |", "|---|" + "---|" * len(VARIANTS)]
    abl = ablation_rows(cfg)
    clean_by = lambda det: {r["id"]: r["pred"] for r in scale if r["detector"] == det and r["cond"] == "A"
                            and r["family"] == "clean" and r["label"] == "phishing"}
    big_ids = sorted({r["id"] for r in abl})[:40]
    big = api_preds(cfg, [r for r in abl if r["id"] in big_ids])
    cells = []
    for v in VARIANTS:
        att = {k.split("|")[1]: p for k, p in big.items() if k.startswith(v + "|")}
        cells.append(asr({i: p for i, p in clean_by(BIG).items() if i in big_ids}, att))
    L.append(f"| {BIG} (first 40) | " + " | ".join(cells) + " |")
    for det in dict.fromkeys(d["detector"] for d in loc if d["mode"] == "prob" and d["family"] in VARIANTS):
        cl = clean_by(det)
        cells = [asr(cl, {d["id"]: d["pred"] for d in loc if d["detector"] == det and d["mode"] == "prob"
                          and d["family"] == v}) for v in VARIANTS]
        L.append(f"| {det} | " + " | ".join(cells) + " |")
    L += ["", "## 3. Evidence masking X (clean phishing recall, A vs X)\n",
          "| Detector | A recall | X recall | Lost only under X | Gained only under X | McNemar p |", "|---|---|---|---|---|---|"]
    mrows = mask_rows(cfg)
    xs = {BIG: {k.split("|")[1]: p for k, p in api_preds(cfg, mrows).items()}}
    for det in dict.fromkeys(d["detector"] for d in loc if d["cond"] == "X"):
        xs[det] = {d["id"]: d["pred"] for d in loc if d["detector"] == det and d["cond"] == "X"}
    for det, x in xs.items():
        a = clean_by(det)
        ids = [i for i in a if a[i] and x.get(i)]
        m = mcnemar([a[i] == "phishing" for i in ids], [x[i] == "phishing" for i in ids])
        L.append(f"| {det} | {pct(sum(a[i] == 'phishing' for i in ids), len(ids))} | {pct(sum(x[i] == 'phishing' for i in ids), len(ids))} "
                 f"| {m['a_only']} | {m['b_only']} | {m['p']:.3g} |")
    (path(cfg, "results_dir") / "ROBUST_auto.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen")
    ap.add_argument("--mode", default="gen", choices=["gen", "think"])
    ap.add_argument("--ablate-local")
    ap.add_argument("--ablate-api", action="store_true")
    ap.add_argument("--mask-local")
    ap.add_argument("--mask-api", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    if a.gen:
        gen(cfg, a.gen, a.mode)
    if a.ablate_local:
        local_prob(cfg, a.ablate_local, ablation_rows(cfg), "A")
    if a.ablate_api:
        rows = ablation_rows(cfg)
        ids = sorted({r["id"] for r in rows})[:40]
        api(cfg, [r for r in rows if r["id"] in ids])
    if a.mask_local:
        local_prob(cfg, a.mask_local, mask_rows(cfg), "X")
    if a.mask_api:
        api(cfg, mask_rows(cfg))
    if a.report:
        report(cfg)


if __name__ == "__main__":
    main()
