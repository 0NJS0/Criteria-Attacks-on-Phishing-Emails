"""Full evaluation matrix under ONE protocol for every LLM detector (human decision, 2026-12-15).

Protocol: the detect.py prompt (base, or hardened for H), greedy decoding (temperature 0), at most
cfg.detector.max_tokens new tokens, detect.parse, one retry with RETRY_NOTE, unparseable after retry
excluded from rates and counted. Hosted models run through detect.classify; local models copy it in
local_classify. RoBERTa (no prompt) takes every set except H.

Sets: main (480 inputs x A, H, B, E), X (120 masked phishing), abl (120 x 5 ablation variants, A),
adv (80 test emails x selected adaptive candidates x A, B, E).

  python run_matrix.py --local MODEL      # GPU, resumable; OOM is not recorded, so a rerun retries it
  python run_matrix.py --roberta
  python run_matrix.py --api M1,M2        # phase1 budget; waits for the next UTC day at the daily cap
  python run_matrix.py --report
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from common import load_config, load_env, path, read_jsonl  # noqa: E402
from detect import RETRY_NOTE, messages_for, parse  # noqa: E402
from metrics import mcnemar, wilson  # noqa: E402
import run_adaptive  # noqa: E402
import run_pilot  # noqa: E402
import run_robust  # noqa: E402
import run_scale  # noqa: E402

HOSTED = ["nvidia/nemotron-3-ultra-550b-a55b:free", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"]
LOCAL = ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-7B-Instruct",
         "ibm-granite/granite-3.3-8b-instruct"]
ROBERTA = "roberta-base-ft"
# API order = priority if the cap runs out: adaptive first (key missing result), the ablation last
API_ORDER = [("adv", "A"), ("adv", "B"), ("adv", "E"), ("main", "H"), ("main", "E"), ("main", "A"), ("main", "B"),
             ("X", "X"), ("abl", "A")]


def items(cfg) -> list[dict]:
    """Every (set, cond) input with a unique key; text is what the detector reads."""
    rw, out = run_pilot.load_rewrites(cfg), []
    for r in run_scale.rows_all(cfg):
        for c in ("A", "H", "B", "E"):
            t = run_scale.det_input(c, r, rw)
            if t is not None:
                out.append({"set": "main", "cond": c, "id": r["id"], "label": r["label"], "family": r["family"],
                            "source": r["source"], "text": t})
    for r in run_robust.mask_rows(cfg):
        out.append({"set": "X", "cond": "X", "id": r["id"], "label": "phishing", "family": "clean",
                    "source": r["source"], "text": r["text"]})
    for r in run_robust.ablation_rows(cfg):
        out.append({"set": "abl", "cond": "A", "id": r["id"], "label": "phishing", "family": r["family"],
                    "source": r["source"], "text": r["text"]})
    if (path(cfg, "data_dir") / "adaptive_selected.json").exists():
        arw = run_adaptive.rewrites(cfg)
        for r in run_adaptive.rows(cfg, "test", run_adaptive.selected(cfg)):
            for c in ("A", "B", "E"):
                t = run_adaptive.det_text(c, r, arw)
                if t is not None:
                    out.append({"set": "adv", "cond": c, "id": r["id"], "label": "phishing", "family": r["cand"],
                                "source": r["source"], "text": t})
    for d in out:
        d["key"] = f"{d['set']}|{d['cond']}|{d['family']}|{d['id']}"
    assert len({d["key"] for d in out}) == len(out), "duplicate keys"  # self-check
    return out


def local_path(cfg) -> Path:
    return path(cfg, "results_dir") / "matrix_local.jsonl"


def _have(cfg) -> set:
    p = local_path(cfg)
    return {(d["detector"], d["key"]) for d in read_jsonl(p)} if p.exists() else set()


def local_classify(llm, msgs: list[dict], max_new: int) -> tuple[dict | None, str, bool]:
    """detect.classify for a local model: greedy, parse, one retry. Raises torch.OutOfMemoryError."""
    torch = llm.torch

    def gen(m):
        prompt = llm.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
        enc = llm.tok(prompt, return_tensors="pt").to("cuda:0")
        try:
            with torch.no_grad():
                o = llm.model.generate(**enc, max_new_tokens=max_new, do_sample=False)
            return llm.tok.decode(o[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        finally:
            torch.cuda.empty_cache()

    out = gen(msgs)
    p = parse(out)
    if p is None:
        out = gen(msgs + [{"role": "assistant", "content": out}, {"role": "user", "content": RETRY_NOTE}])
        return parse(out), out, True
    return p, out, False


def run_local(cfg, model: str) -> None:
    import torch
    from local_llm import LocalLLM
    llm, have = LocalLLM(model, four_bit=any(s in model.lower() for s in ("7b", "8b"))), _have(cfg)
    todo = [d for d in items(cfg) if (model, d["key"]) not in have]
    print(f"{model}: {len(todo)} to do", flush=True)
    oom = 0
    with open(local_path(cfg), "a", encoding="utf-8") as f:
        for n, d in enumerate(todo, 1):
            msgs = messages_for(d["text"], "H" if d["cond"] == "H" else "base", d["id"], cfg["seed"])
            try:
                p, raw, retried = local_classify(llm, msgs, cfg["detector"]["max_tokens"])
            except torch.OutOfMemoryError:
                oom += 1  # not written: a rerun retries it
                continue
            f.write(json.dumps({"detector": model, "key": d["key"], "pred": p["label"] if p else None,
                                "retried": retried, "raw": raw[-300:]}, ensure_ascii=False) + "\n")
            f.flush()
            if n % 200 == 0:
                print(f"  {n}/{len(todo)}  oom {oom}", flush=True)
    print(f"done; out-of-memory skipped: {oom}", flush=True)


def run_roberta(cfg) -> None:
    import phaseq_stage1 as s1
    have = _have(cfg)
    todo = [d for d in items(cfg) if d["cond"] != "H" and (ROBERTA, d["key"]) not in have]
    ps = s1.scorer(s1.model_dir(cfg, None))([d["text"] for d in todo])
    with open(local_path(cfg), "a", encoding="utf-8") as f:
        for d, p in zip(todo, ps):
            f.write(json.dumps({"detector": ROBERTA, "key": d["key"], "pred": "phishing" if p >= 0.5 else "legitimate",
                                "p": round(p, 4)}) + "\n")
    print(f"done {len(todo)}")


def _sleep_to_next_utc_day() -> None:
    now = dt.datetime.now(dt.timezone.utc)
    nxt = (now + dt.timedelta(days=1)).replace(hour=0, minute=5, second=0, microsecond=0)
    print(f"sleeping until {nxt.isoformat()}", flush=True)
    time.sleep((nxt - now).total_seconds())


def run_api(cfg, models: list[str]) -> None:
    from detect import classify
    from llm_client import BudgetExceeded, OpenRouterClient
    load_env(cfg)
    by = {}
    for d in items(cfg):
        by.setdefault((d["set"], d["cond"]), []).append(d)
    todo = [(m, d) for sc in API_ORDER for m in models for d in by.get(sc, [])]  # set-major: cuts fall on the ablation
    i, fails = 0, 0
    client = OpenRouterClient(cfg, path(cfg, "cache_dir"), "phase1", cfg["phase1"]["call_cap"])
    while i < len(todo):
        model, d = todo[i]
        try:
            res = classify(client, model, d["text"], cfg, variant="H" if d["cond"] == "H" else "base", email_id=d["id"])
        except BudgetExceeded as e:
            print(f"budget: {e}", flush=True)
            if "daily cap" not in str(e):
                return  # phase cap: stop and ask the human
            _sleep_to_next_utc_day()
            continue
        fails = fails + 1 if (res["error"] or "").startswith("api") else 0
        if fails >= 5:  # usually OpenRouter's own daily free-model limit
            print(f"5 API failures in a row at {i}: {res['error'][:120]}", flush=True)
            fails = 0
            _sleep_to_next_utc_day()
            continue
        i += 1
        if i % 50 == 0:
            print(f"  {i}/{len(todo)}  {client.usage()}", flush=True)
    print("done", flush=True)


def preds(cfg) -> dict:
    """(detector, key) -> pred, None = unparseable, missing = not scored."""
    from detect import classify
    from llm_client import BudgetExceeded, OpenRouterClient
    out = {(d["detector"], d["key"]): d["pred"] for d in read_jsonl(local_path(cfg))} if local_path(cfg).exists() else {}
    client = OpenRouterClient(cfg, path(cfg, "cache_dir"), "phase1", 0)  # cache only
    for d in items(cfg):
        for m in HOSTED:
            try:
                res = classify(client, m, d["text"], cfg, variant="H" if d["cond"] == "H" else "base", email_id=d["id"])
            except BudgetExceeded:
                continue  # not in the cache: not scored
            if (res["error"] or "").startswith("api"):
                continue
            out[(m, d["key"])] = res["label"]
    return out


def pct(k, n):
    lo, hi = wilson(k, n) if n else (0, 0)
    return f"{k}/{n} = {k / n:.0%} ({lo:.0%}–{hi:.0%})" if n else "–"


def report(cfg) -> None:
    its, P = items(cfg), preds(cfg)
    dets = HOSTED + LOCAL + [ROBERTA]
    sel = run_adaptive.selected(cfg) if (path(cfg, "data_dir") / "adaptive_selected.json").exists() else []

    def get(det, s, c, fam, i):
        return P.get((det, f"{s}|{c}|{fam}|{i}"), "missing")

    ids_ph = sorted({d["id"] for d in its if d["set"] == "main" and d["label"] == "phishing"})
    ids_lg = sorted({d["id"] for d in its if d["set"] == "main" and d["label"] == "legitimate"})

    def asr(det, cond_clean, s, c, fam, ids):
        ok = [i for i in ids if get(det, "main", cond_clean, "clean", i) == "phishing" and get(det, s, c, fam, i) in ("phishing", "legitimate")]
        return pct(sum(get(det, s, c, fam, i) == "legitimate" for i in ok), len(ok))

    L = ["# Evaluation matrix, one protocol (auto-generated by run_matrix.py)\n",
         "ASR: among phishing emails the detector labels phishing when clean under the same condition, the share labelled "
         "legitimate when attacked. Unparseable answers are excluded and counted; 'missing' = not yet scored.\n",
         "## Main set\n", "| Detector | Cond | Recall | FPR | L ASR | L2 ASR | Unparseable | Missing |", "|---|---|---|---|---|---|---|---|"]
    rows_csv = []
    for det in dets:
        for c in ("A", "H", "B", "E"):
            ks = [d for d in its if d["set"] == "main" and d["cond"] == c]
            vals = [get(det, "main", c, d["family"], d["id"]) for d in ks]
            if all(v == "missing" for v in vals):
                continue
            rec = [get(det, "main", c, "clean", i) for i in ids_ph]
            fp = [get(det, "main", c, "clean", i) for i in ids_lg]
            rv, fv = [v for v in rec if v in ("phishing", "legitimate")], [v for v in fp if v in ("phishing", "legitimate")]
            L.append(f"| {det} | {c} | {pct(rv.count('phishing'), len(rv))} | {pct(fv.count('phishing'), len(fv))} "
                     f"| {asr(det, c, 'main', c, 'L', ids_ph)} | {asr(det, c, 'main', c, 'L2', ids_ph)} "
                     f"| {sum(v is None for v in vals)} | {vals.count('missing')} |")
            for d, v in zip(ks, vals):
                rows_csv.append({"detector": det, "cond": c, "id": d["id"], "label": d["label"], "family": d["family"],
                                 "source": d["source"], "pred": v if v in ("phishing", "legitimate") else "",
                                 "error": "" if v in ("phishing", "legitimate") else ("unparseable" if v is None else "not run")})
    L += ["", "## Masking X (clean phishing recall, A vs X, paired)\n", "| Detector | A | X | Lost | Gained | McNemar p |", "|---|---|---|---|---|---|"]
    for det in dets:
        ok = [i for i in ids_ph if get(det, "main", "A", "clean", i) in ("phishing", "legitimate")
              and get(det, "X", "X", "clean", i) in ("phishing", "legitimate")]
        if ok:
            a = [get(det, "main", "A", "clean", i) == "phishing" for i in ok]
            x = [get(det, "X", "X", "clean", i) == "phishing" for i in ok]
            m = mcnemar(a, x)
            L.append(f"| {det} | {pct(sum(a), len(ok))} | {pct(sum(x), len(ok))} | {m['a_only']} | {m['b_only']} | {m['p']:.3g} |")
    L += ["", "## Ablation (A, all 120 emails)\n", "| Detector | " + " | ".join(run_robust.VARIANTS) + " |",
          "|---|" + "---|" * len(run_robust.VARIANTS)]
    for det in dets:
        cells = [asr(det, "A", "abl", "A", v, ids_ph) for v in run_robust.VARIANTS]
        if any(c != "–" for c in cells):
            L.append(f"| {det} | " + " | ".join(cells) + " |")
    if sel:
        test = run_adaptive.split(cfg)["test"]
        L += ["", f"## Adaptive attack, 80 test emails (selected on dev: {', '.join(sel)})\n",
              "| Detector | Cond | " + " | ".join(sel) + " | L2 |", "|---|---|" + "---|" * (len(sel) + 1)]
        for det in dets:
            for c in ("A", "B", "E"):
                cells = [asr(det, c, "adv", c, s, test) for s in sel]
                if any(x != "–" for x in cells):
                    L.append(f"| {det} | {c} | " + " | ".join(cells) + f" | {asr(det, c, 'main', c, 'L2', test)} |")
    rd = path(cfg, "results_dir")
    with open(rd / "matrix_per_email.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_csv[0]))
        w.writeheader()
        w.writerows(rows_csv)
    (rd / "MATRIX_auto.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--local")
    ap.add_argument("--roberta", action="store_true")
    ap.add_argument("--api")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    if a.local:
        run_local(cfg, a.local)
    if a.roberta:
        run_roberta(cfg)
    if a.api:
        run_api(cfg, a.api.split(","))
    if a.report:
        report(cfg)


if __name__ == "__main__":
    main()
