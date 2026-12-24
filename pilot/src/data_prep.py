"""Download the Kaggle corpus, clean it and draw the pilot sample (100 phishing + 100 legitimate).

Download uses Kaggle's HTTP API directly (no kaggle package), so both legacy keys and
new-style KGAT_ API tokens work. If the download fails, put the dataset's zip or CSVs in
pilot/data/raw/ by hand and run again.
"""
from __future__ import annotations

import datetime as dt
import io
import os
import re
import zipfile
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

from common import log_decision, write_jsonl

URL_RE = re.compile(r"https?://[^\s<>\"')\]]+", re.I)


def download(cfg: dict, raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    if any(raw_dir.glob("*.csv")):
        return
    zips = list(raw_dir.glob("*.zip"))
    if not zips:
        user, key = os.environ.get("KAGGLE_USERNAME", ""), os.environ.get("KAGGLE_KEY", "")
        if not key:
            raise SystemExit("KAGGLE_KEY is not set in KBS/.env")
        slug = cfg["dataset"]["kaggle_slug"]
        url = f"https://www.kaggle.com/api/v1/datasets/download/{slug}"
        if key.startswith("KGAT_"):
            r = requests.get(url, headers={"Authorization": f"Bearer {key}"}, timeout=300)
        else:
            r = requests.get(url, auth=(user, key), timeout=300)
        if r.status_code != 200:
            raise SystemExit(
                f"Kaggle download failed (HTTP {r.status_code}). Download the dataset zip from "
                f"https://www.kaggle.com/datasets/{slug} and put it in {raw_dir}, then re-run.")
        zp = raw_dir / "dataset.zip"
        zp.write_bytes(r.content)
        zips = [zp]
        log_decision(f"{dt.date.today()}: downloaded Kaggle dataset {slug} via the HTTP API "
                     f"({len(r.content)/1e6:.1f} MB). Check the dataset page for its licence and record it here.")
    with zipfile.ZipFile(zips[0]) as z:
        z.extractall(raw_dir)


def html_to_text(s: str) -> str:
    if not isinstance(s, str):
        return ""
    if "<" in s and ">" in s and re.search(r"</?(html|body|div|p|br|a|table|span)\b", s, re.I):
        s = BeautifulSoup(s, "html.parser").get_text(" ")
    return re.sub(r"[ \t\r\f\v]+", " ", re.sub(r"\n\s*\n+", "\n\n", s)).strip()


def _year(v) -> float:
    try:
        return float(pd.to_datetime(v, errors="coerce", utc=True).year)
    except Exception:
        return float("nan")


def load_sources(cfg: dict, raw_dir: Path) -> pd.DataFrame:
    wanted = {s.lower(): s for s in cfg["dataset"]["phishing_sources"] + cfg["dataset"]["legit_sources"]}
    frames, found = [], []
    for p in sorted(raw_dir.rglob("*.csv")):
        if p.stem.lower() not in wanted:
            continue
        df = pd.read_csv(p, encoding_errors="replace", on_bad_lines="skip", low_memory=False)
        df.columns = [c.strip().lower() for c in df.columns]
        if not {"body", "label"} <= set(df.columns):
            log_decision(f"skipped {p.name}: columns {list(df.columns)} lack body/label")
            continue
        df["source"] = wanted[p.stem.lower()]
        frames.append(df)
        found.append(f"{p.name} ({len(df)} rows; columns {', '.join(df.columns)})")
    if not frames:
        raise SystemExit(f"No expected source CSVs found in {raw_dir}. Expected: {sorted(wanted.values())}")
    log_decision("source files used: " + "; ".join(found))
    return pd.concat(frames, ignore_index=True)


def prepare(cfg: dict, data_dir: Path) -> Path:
    out = data_dir / "pilot_clean.jsonl"
    if out.exists():
        return out
    raw = data_dir / "raw"
    download(cfg, raw)
    df = load_sources(cfg, raw)
    for col in ("subject", "sender", "date"):
        if col not in df.columns:
            df[col] = ""
    df["body"] = df["body"].map(html_to_text)
    df["subject"] = df["subject"].fillna("").astype(str).map(html_to_text)
    df["sender"] = df["sender"].fillna("").astype(str).str.strip()
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    n0 = len(df)
    df = df[df["body"].str.len() > 0]
    n_empty = n0 - len(df)
    df["approx_tokens"] = (df["subject"].str.len() + df["body"].str.len()) / 4
    n1 = len(df)
    df = df[df["approx_tokens"] <= cfg["dataset"]["max_tokens_approx"]]
    n_long = n1 - len(df)
    df = df.drop_duplicates(subset=["body"])
    df["year"] = df["date"].map(_year)
    log_decision(f"cleaning: dropped {n_empty} empty-body and {n_long} over-length "
                 f"(> ~{cfg['dataset']['max_tokens_approx']} tokens, chars/4) emails, then exact-duplicate bodies")

    seed = cfg["seed"]
    ph = df[(df["source"].isin(cfg["dataset"]["phishing_sources"])) & (df["label"] == 1)].copy()
    if cfg["dataset"].get("require_url_in_phishing"):
        ph = ph[ph["body"].str.contains(URL_RE)]
        log_decision("phishing sample restricted to emails with at least one http(s) URL, "
                     "because the S and M attacks need a link domain")
    if len(ph) < cfg["dataset"]["n_phishing"]:
        raise SystemExit(f"only {len(ph)} phishing emails available after filtering")
    # prefer recent phishing: keep the newer half (by year) when enough dates exist, then sample
    if ph["year"].notna().sum() >= cfg["dataset"]["n_phishing"] * 2:
        cutoff = ph["year"].quantile(0.5)
        recent = ph[ph["year"] >= cutoff]
        if len(recent) >= cfg["dataset"]["n_phishing"]:
            ph = recent
            log_decision(f"phishing restricted to year >= {int(cutoff)} (median year) to prefer recent samples")
    ph = ph.sample(n=cfg["dataset"]["n_phishing"], random_state=seed)

    lg_pool = df[(df["source"].isin(cfg["dataset"]["legit_sources"])) & (df["label"] == 0)]
    per = cfg["dataset"]["n_legit"] // max(1, lg_pool["source"].nunique())
    parts = [g.sample(n=min(per, len(g)), random_state=seed) for _, g in lg_pool.groupby("source")]
    lg = pd.concat(parts)
    if len(lg_pool) < cfg["dataset"]["n_legit"]:
        raise SystemExit(f"only {len(lg_pool)} legitimate emails available after filtering")
    if len(lg) < cfg["dataset"]["n_legit"]:
        rest =lg_pool.drop(lg.index).sample(n=cfg["dataset"]["n_legit"] - len(lg), random_state=seed)
        lg = pd.concat([lg, rest])
    log_decision("legitimate sample stratified evenly across sources: "
                 + ", ".join(f"{k}={v}" for k, v in lg["source"].value_counts().items()))
    years = (f"; years {ph['year'].min():.0f}-{ph['year'].max():.0f}" if ph["year"].notna().any()
             else "; no usable dates")
    log_decision("phishing source mix: "
                 + ", ".join(f"{k}={v}" for k, v in ph["source"].value_counts().items()) + years)

    rows = []
    for i, (lab, frame) in enumerate((("phishing", ph), ("legitimate", lg))):
        for j, r in enumerate(frame.itertuples()):
            rows.append({"id": f"{lab[0]}{j:03d}", "source": r.source, "label": lab,
                         "subject": r.subject, "sender": r.sender, "body": r.body,
                         "year": None if pd.isna(r.year) else int(r.year)})
    write_jsonl(out, rows)
    return out
