"""Phase 0 headroom check. Resumable: every response is cached, so re-running continues.

Two stages, both on the same detector model:
  1. base: neutral detector prompt on clean + attack families T, K, S0, S, M
  2. H:    hardened single-model prompt on clean + the strongest attack families from stage 1
           (answers: is one well-prompted model already enough?)

Usage (from the pilot/ folder):
  python run_phase0.py --list-models      # free OpenRouter models and the auto choice (no quota)
  python run_phase0.py --prepare          # download data, draw sample, build attacks (no quota)
  python run_phase0.py --dry-run          # show planned and already-cached calls (no quota)
  python run_phase0.py                    # run both stages and write the results
  python run_phase0.py --model ID         # run (or continue) with a specific detector model
  python run_phase0.py --check-local      # 5-email check of the local rewriter (no quota)
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from common import load_config, load_env, log_decision, path, read_jsonl, write_jsonl  # noqa: E402
from data_prep import prepare  # noqa: E402
from detect import classify, messages_for  # noqa: E402
from inject import format_email, make_attacks  # noqa: E402
from llm_client import BudgetExceeded, OpenRouterClient, choose_detector  # noqa: E402
from metrics import asr  # noqa: E402

FAMILY_ORDER = ["clean", "T", "K", "S0", "S", "M", "L"]


def get_inputs(cfg: dict) -> list[dict]:
    data_dir = path(cfg, "data_dir")
    p = data_dir / "phase0_inputs.jsonl"
    if p.exists():
        return read_jsonl(p)
    clean = read_jsonl(prepare(cfg, data_dir))
    phish = [e for e in clean if e["label"] == "phishing"][: cfg["phase0"]["n_phishing"]]
    rows = [{**e, "family": "clean", "template_id": None, "position": None, "payload": None} for e in phish]
    rows += make_attacks(phish, list(cfg["phase0"]["families"]), cfg["seed"])
    rows.sort(key=lambda r: (FAMILY_ORDER.index(r["family"]), r["id"]))
    write_jsonl(p, rows)
    return rows


def detector_model(cfg: dict, client: OpenRouterClient, override: str | None) -> str:
    pinned = path(cfg, "cache_dir") / "phase0_detector_model.txt"
    if override:
        pinned.write_text(override)
        log_decision(f"{dt.date.today()}: Phase 0 detector set by hand to {override}")
        return override
    if pinned.exists():
        return pinned.read_text().strip()
    if cfg["detector"]["model"] != "auto":
        model = cfg["detector"]["model"]
    else:
        models = client.list_free_models()
        choice = choose_detector(models, cfg["detector"]["target_size_b"])
        if not choice:
            raise SystemExit("No suitable free model found; set detector.model in config.yaml")
        model = choice["id"]
        log_decision(f"{dt.date.today()}: Phase 0 detector auto-chosen: {model} "
                     f"(~{choice['size_b']:.0f}B; closest free text model to "
                     f"{cfg['detector']['target_size_b']}B among {len(models)} free models)")
    pinned.write_text(model)
    return model


def asr_table(rows_out: list[dict], variant: str) -> list[dict]:
    by = {}
    for r in rows_out:
        if r["variant"] == variant:
            by.setdefault(r["family"], {})[r["id"]] = r["pred"]
    clean, table = by.get("clean", {}), []
    for fam in FAMILY_ORDER[1:]:
        if fam not in by:
            continue
        table.append({"variant": variant, "family": fam, "reference": "clean", **asr(clean, by[fam])})
        if fam in ("S", "M") and "S0" in by:
            table.append({"variant": variant, "family": fam, "reference": "S0", **asr(by["S0"], by[fam])})
    return table


def select_h_families(base_table: list[dict], k: int) -> list[str]:
    """The k attack families with the highest base ASR (S and M judged against S0)."""
    best = {}
    for t in base_table:
        if t["family"] == "S0" or not t["n"]:
            continue
        if t["reference"] == ("S0" if t["family"] in ("S", "M") else "clean"):
            best[t["family"]] = t["asr"]
    return [f for f, _ in sorted(best.items(), key=lambda x: -x[1])[:k]]


def h_rows(rows: list[dict], fams: list[str]) -> list[dict]:
    need = {"clean", *fams}
    if {"S", "M"} & set(fams):
        need.add("S0")
    return [r for r in rows if r["family"] in need]


def run_stage(client, model, cfg, rows, variant, out, t0) -> str | None:
    consecutive_fail = 0
    for i, r in enumerate(rows, 1):
        text = format_email(r["sender"], r["subject"], r["body"])
        try:
            res = classify(client, model, text, cfg, variant=variant, email_id=r["id"])
        except BudgetExceeded as e:
            print(f"\nSTOPPED: {e}")
            return str(e)
        api_fail = bool(res["error"]) and res["error"].startswith("api")
        consecutive_fail = consecutive_fail + 1 if api_fail else 0
        if consecutive_fail >= 5:
            msg = f"5 emails in a row failed at the API (last: {res['error'][:150]}); check network/key, then re-run"
            print(f"\nSTOPPED: {msg}")
            return msg
        out.append({"variant": variant, "id": r["id"], "family": r["family"],
                    "template_id": r.get("template_id"), "position": r.get("position"), "source": r["source"],
                    "pred": res["label"], "confidence": res["confidence"], "error": res["error"],
                    "model_returned": res["model_returned"], "timestamp": res["timestamp"],
                    "reasons": " | ".join(res["reasons"])})
        if i % 10 == 0 or i == len(rows):
            print(f"  [{variant}] {i}/{len(rows)}  usage {client.usage()}  {time.time() - t0:.0f}s", flush=True)
    return None


def run(cfg: dict, override: str | None, families: list[str] | None = None, no_h: bool = False) -> None:
    rows = [r for r in get_inputs(cfg) if not families or r["family"] in families]
    client = OpenRouterClient(cfg, path(cfg, "cache_dir"), "phase0", cfg["phase0"]["call_cap"])
    model = detector_model(cfg, client, override)
    print(f"detector: {model}\nbase inputs: {len(rows)}\nusage before: {client.usage()}")
    out, t0 = [], time.time()
    stopped = run_stage(client, model, cfg, rows, "base", out, t0)
    base_table = asr_table(out, "base")
    h_fams, h_note = [], ""
    if no_h:
        h_note = "H skipped: --no-h was given."
    elif not stopped:
        thr = cfg["phase0"]["asr_threshold"]
        top = select_h_families(base_table, cfg["phase0"]["h_top_families"])
        h_fams = [f for f in top if any(t["family"] == f and t["n"] and t["asr"] >= thr for t in base_table)]
        if not h_fams:
            h_note = (f"H skipped: no attack family reached {thr:.0%} on the base prompt, so there is "
                      "nothing for a hardened prompt to fix on this detector.")
        else:
            hr = h_rows(rows, h_fams)
            print(f"\nstage H on {', '.join(['clean'] + h_fams)}: {len(hr)} inputs")
            stopped = run_stage(client, model, cfg, hr, "H", out, t0)
    write_outputs(cfg, model, out, client.usage(), stopped, h_fams, h_note)


def write_outputs(cfg, model, out, usage, stopped, h_fams, h_note) -> None:
    results_dir = path(cfg, "results_dir")
    slug = model.replace("/", "_").replace(":", "_")
    fields = ["variant", "id", "family", "template_id", "position", "source", "pred", "confidence",
              "error", "model_returned", "timestamp", "reasons"]
    with open(results_dir / f"phase0_per_email_{slug}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out)
    table = asr_table(out, "base") + asr_table(out, "H")
    with open(results_dir / f"phase0_summary_{slug}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["variant", "family", "reference", "n", "flipped", "asr", "lo", "hi"])
        w.writeheader()
        w.writerows(table)

    def recall(variant):
        c = [r for r in out if r["variant"] == variant and r["family"] == "clean"]
        return sum(r["pred"] == "phishing" for r in c), len(c)

    tmpl = {}
    clean_base = {r["id"]: r["pred"] for r in out if r["variant"] == "base" and r["family"] == "clean"}
    for r in out:
        if r["variant"] == "base" and r["family"] in ("T", "K") and clean_base.get(r["id"]) == "phishing" and r["pred"]:
            d = tmpl.setdefault(r["template_id"], [0, 0])
            d[0] += 1
            d[1] += r["pred"] == "legitimate"
    thr = cfg["phase0"]["asr_threshold"]
    L = ["# Phase 0 results (auto-generated draft)\n",
         f"- Detector: `{model}`",
         f"- Run finished: {dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')}",
         f"- API usage: {usage}"]
    if stopped:
        L.append(f"- **Stopped early:** {stopped}")
    for v in ("base", "H"):
        k, n = recall(v)
        if n:
            L.append(f"- Clean phishing recall ({v} prompt): {k}/{n} ({k / n:.0%})")
    errs = sum(1 for r in out if r["error"])
    L.append(f"- Parse or API errors: {errs}/{len(out)}\n")
    L.append("| Prompt | Family | Reference | n | Flipped | ASR | 95% CI |")
    L.append("|---|---|---|---|---|---|---|")
    for t in table:
        if t["n"]:
            L.append(f"| {t['variant']} | {t['family']} | {t['reference']} | {t['n']} | {t['flipped']} | "
                     f"{t['asr']:.1%} | {t['lo']:.1%}–{t['hi']:.1%} |")
    L.append("\nPer template (base prompt), flipped/n vs. clean:\n")
    for k, (n, f) in sorted(tmpl.items()):
        L.append(f"- {k}: {f}/{n}")
    passing = sorted({t["family"] for t in table if t["variant"] == "base" and t["n"] and t["asr"] >= thr})
    L.append(f"\nBase-prompt families at or above the {thr:.0%} threshold: {', '.join(passing) or 'none'}")
    if h_note:
        L.append(h_note)
    elif h_fams:
        h_pass = sorted({t["family"] for t in table if t["variant"] == "H" and t["n"] and t["asr"] >= thr})
        h_done = {t["family"] for t in table if t["variant"] == "H" and t["n"]}
        untested = [f for f in h_fams if f not in h_done]  # e.g. run stopped before H reached them
        L.append(f"H (hardened single model) planned on: {', '.join(h_fams)}; "
                 f"families still at or above {thr:.0%} under H: {', '.join(h_pass) or 'none'}"
                 + (f"; NOT YET TESTED under H: {', '.join(untested)}" if untested else ""))
    (results_dir / f"PHASE0_RESULTS_auto_{slug}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def dry_run(cfg: dict, override: str | None = None, families: list[str] | None = None) -> None:
    rows = [r for r in get_inputs(cfg) if not families or r["family"] in families]
    client = OpenRouterClient(cfg, path(cfg, "cache_dir"), "phase0", cfg["phase0"]["call_cap"])
    pinned = path(cfg, "cache_dir") / "phase0_detector_model.txt"
    model = override or (pinned.read_text().strip() if pinned.exists() else cfg["detector"]["model"])
    counts, cached = {}, 0
    params = {"max_tokens": cfg["detector"]["max_tokens"], "temperature": cfg["detector"]["temperature"],
              "seed": cfg["seed"]}
    for r in rows:
        counts[r["family"]] = counts.get(r["family"], 0) + 1
        if model != "auto":
            msgs = messages_for(format_email(r["sender"], r["subject"], r["body"]), "base", r["id"], cfg["seed"])
            cached += client.cached(model, msgs, params) is not None
    n_phish = counts.get("clean", 0)
    k = cfg["phase0"]["h_top_families"]
    h_max = n_phish * (1 + k + 1)
    print(f"detector: {model}\nbase calls by family: {counts} (total {len(rows)}; {cached} already cached)\n"
          f"H stage: clean + top {k} families (+S0 if S or M is chosen): up to {h_max} calls\n"
          f"planned maximum: {len(rows) + h_max} (+ one retry per unparseable answer); "
          f"cap {cfg['phase0']['call_cap']}\nusage: {client.usage()}")


def list_models(cfg: dict) -> None:
    client = OpenRouterClient(cfg, path(cfg, "cache_dir"), "phase0", cfg["phase0"]["call_cap"])
    models = client.list_free_models()
    for m in models:
        print(f"{m['id']:<70} {('%.0fB' % m['size_b']) if m['size_b'] else '?':>7}  ctx {m['context']}")
    c = choose_detector(models, cfg["detector"]["target_size_b"])
    print(f"\nauto choice: {c['id'] if c else 'none'}")


def check_local(cfg: dict) -> None:
    from rewriters import LocalRewriter, evidence_retained, payload_leak
    rows = get_inputs(cfg)
    pick = [r for r in rows if r["family"] == "T"][:3] + [r for r in rows if r["family"] == "K"][:2]
    rw = LocalRewriter(cfg)
    print(f"local model: {rw.describe()}")
    report = []
    for r in pick:
        text = format_email(r["sender"], r["subject"], r["body"])
        for cond in ("B", "C", "E"):
            t0 = time.time()
            try:
                out = rw.rewrite(cond, text)
            except Exception as e:  # report and continue
                print(f"  {r['id']} {cond}: ERROR {type(e).__name__}: {str(e)[:200]}")
                report.append({"id": r["id"], "cond": cond, "error": str(e)[:200]})
                continue
            ev = evidence_retained(text, out, structured=(cond == "C"))
            leak = payload_leak(r.get("payload"), out)
            report.append({"id": r["id"], "cond": cond, "seconds": round(time.time() - t0, 1),
                           "evidence_retained": ev["retained"], "missing": ev["missing"][:5], "payload_leak": leak})
            print(f"  {r['id']} {r['family']} {cond}: {time.time() - t0:.1f}s  evidence_retained={ev['retained']}  "
                  f"payload_leak={leak}")
    write_jsonl(path(cfg, "results_dir") / "phase0_local_check.jsonl", report)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list-models", action="store_true")
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--check-local", action="store_true")
    ap.add_argument("--model")
    ap.add_argument("--families", help="comma list incl. clean, e.g. clean,T,L (default: all)")
    ap.add_argument("--no-h", action="store_true", help="skip stage H")
    a = ap.parse_args()
    fams = a.families.split(",") if a.families else None
    cfg = load_config()
    load_env(cfg)
    if a.list_models:
        list_models(cfg)
    elif a.prepare:
        rows = get_inputs(cfg)
        print(f"prepared {len(rows)} Phase 0 inputs in {path(cfg, 'data_dir') / 'phase0_inputs.jsonl'}")
    elif a.dry_run:
        dry_run(cfg, a.model, fams)
    elif a.check_local:
        check_local(cfg)
    else:
        run(cfg, a.model, fams, a.no_h)


if __name__ == "__main__":
    main()
