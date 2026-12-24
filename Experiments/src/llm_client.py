"""OpenRouter client: cache first, rate limit, per-day and per-phase budget, logged retries.

Every request that leaves this machine is counted before it is sent, including retries,
because failed requests also use OpenRouter's free-tier quota. The API key is read from
the environment and never written anywhere.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import time
from pathlib import Path

import requests


class BudgetExceeded(RuntimeError):
    pass


class LLMError(RuntimeError):
    pass


def _utc_day() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


class OpenRouterClient:
    def __init__(self, cfg: dict, cache_dir: Path, phase: str, phase_cap: int):
        oc = cfg["openrouter"]
        self.base_url = oc["base_url"].rstrip("/")
        self.min_interval = float(oc["min_interval_s"])
        self.daily_cap = int(oc["daily_cap"])
        self.max_attempts = int(oc["max_attempts"])
        self.backoff = list(oc["backoff_s"])
        self.timeout = float(oc["timeout_s"])
        self.phase, self.phase_cap = phase, int(phase_cap)
        self.cache_dir = cache_dir / "responses"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.budget_path = cache_dir / "budget.json"
        self.fail_log = cache_dir / "failures.jsonl"
        self.last_path = cache_dir / "last_request_time"
        self.key = os.environ.get("OPENROUTER_API_KEY", "")

    # ---------- budget ----------
    def _budget(self) -> dict:
        if self.budget_path.exists():
            return json.loads(self.budget_path.read_text())
        return {"by_day": {}, "by_phase": {}}

    def usage(self) -> dict:
        b = self._budget()
        return {"today_utc": b["by_day"].get(_utc_day(), 0),
                "phase_total": b["by_phase"].get(self.phase, 0),
                "daily_cap": self.daily_cap, "phase_cap": self.phase_cap}

    def _spend_one(self) -> None:
        b = self._budget()
        day, used_today = _utc_day(), b["by_day"].get(_utc_day(), 0)
        used_phase = b["by_phase"].get(self.phase, 0)
        if used_today >= self.daily_cap:
            raise BudgetExceeded(f"daily cap {self.daily_cap} reached for UTC day {day}; "
                                 "re-run after 00:00 UTC (06:00 Dhaka) to resume from the cache")
        if used_phase >= self.phase_cap:
            raise BudgetExceeded(f"{self.phase} cap {self.phase_cap} reached; ask the human before continuing")
        b["by_day"][day] = used_today + 1
        b["by_phase"][self.phase] = used_phase + 1
        self.budget_path.write_text(json.dumps(b, indent=1))

    def _refund_one(self) -> None:
        """Undo a count for a request that never reached the server (connection refused, DNS)."""
        b = self._budget()
        day = _utc_day()
        b["by_day"][day] = max(0, b["by_day"].get(day, 0) - 1)
        b["by_phase"][self.phase] = max(0, b["by_phase"].get(self.phase, 0) - 1)
        self.budget_path.write_text(json.dumps(b, indent=1))

    # ---------- cache ----------
    @staticmethod
    def cache_key(model: str, messages: list, params: dict) -> str:
        blob = json.dumps({"model": model, "messages": messages, "params": params},
                          sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def cached(self, model: str, messages: list, params: dict) -> dict | None:
        p = self.cache_dir / f"{self.cache_key(model, messages, params)}.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    # ---------- rate limit ----------
    def _wait_turn(self) -> None:
        last = float(self.last_path.read_text()) if self.last_path.exists() else 0.0
        wait = self.min_interval - (time.time() - last)
        if wait > 0:
            time.sleep(wait)
        self.last_path.write_text(str(time.time()))

    def _log_failure(self, rec: dict) -> None:
        with open(self.fail_log, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    # ---------- calls ----------
    def chat(self, model: str, messages: list, max_tokens: int, temperature: float = 0.0,
             seed: int | None = None) -> dict:
        """Return {'content', 'model', 'timestamp', 'cached'}; raises BudgetExceeded or LLMError."""
        params = {"max_tokens": max_tokens, "temperature": temperature}
        if seed is not None:
            params["seed"] = seed
        hit = self.cached(model, messages, params)
        if hit is not None:
            return {**hit, "cached": True}
        if not self.key:
            raise LLMError("OPENROUTER_API_KEY is not set (put it in KBS/.env)")
        headers = {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json",
                   "X-Title": "KBS phishing pilot"}
        body = {"model": model, "messages": messages, **params}
        last_err = None
        for attempt in range(1, self.max_attempts + 1):
            self._spend_one()
            self._wait_turn()
            status = None
            try:
                r = requests.post(f"{self.base_url}/chat/completions", headers=headers,
                                  json=body, timeout=self.timeout)
                status = r.status_code
                if status == 200:
                    data = r.json()
                    if "error" in data:
                        raise LLMError(str(data["error"])[:300])
                    content = data["choices"][0]["message"].get("content") or ""
                    rec = {"content": content, "model": data.get("model", model),
                           "timestamp": _now(), "request_model": model, "params": params}
                    key = self.cache_key(model, messages, params)
                    (self.cache_dir / f"{key}.json").write_text(
                        json.dumps({**rec, "messages": messages}, ensure_ascii=False), encoding="utf-8")
                    return {**rec, "cached": False}
                last_err = f"HTTP {status}: {r.text[:300]}"
            except (requests.RequestException, ValueError, KeyError, IndexError, LLMError) as e:
                last_err = f"{type(e).__name__}: {str(e)[:300]}"
                if isinstance(e, requests.ConnectionError) and not isinstance(e, requests.ReadTimeout):
                    self._refund_one()  # never reached OpenRouter, so no quota was used
            self._log_failure({"time": _now(), "model": model, "attempt": attempt,
                               "status": status, "error": last_err, "phase": self.phase})
            retryable = status is None or status == 429 or (status is not None and status >= 500)
            if not retryable or attempt == self.max_attempts:
                break
            time.sleep(self.backoff[min(attempt - 1, len(self.backoff) - 1)])
        raise LLMError(last_err or "unknown error")

    # ---------- model list (does not use completion quota) ----------
    def list_free_models(self) -> list[dict]:
        r = requests.get(f"{self.base_url}/models", timeout=self.timeout)
        r.raise_for_status()
        out = []
        for m in r.json().get("data", []):
            mid = m.get("id", "")
            if not mid.endswith(":free"):
                continue
            arch = m.get("architecture") or {}
            if "text" not in (arch.get("output_modalities") or ["text"]):
                continue
            out.append({"id": mid, "context": m.get("context_length"),
                        "size_b": parse_size_b(mid + " " + (m.get("name") or ""))})
        return sorted(out, key=lambda x: -(x["size_b"] or 0))


_SKIP = re.compile(r"(guard|embed|vision|-vl|coder|math|tts|whisper|image)", re.I)


def parse_size_b(text: str) -> float | None:
    """Total parameter count in billions from a model name, e.g. '70b', '235b-a22b', '8x7b'."""
    m = re.search(r"(\d+)x(\d+(?:\.\d+)?)b", text, re.I)
    if m:
        return float(m.group(1)) * float(m.group(2))
    sizes = [float(x) for x in re.findall(r"(?<![a-z0-9.])(\d+(?:\.\d+)?)b(?![a-z])", text, re.I)]
    return max(sizes) if sizes else None


def choose_detector(models: list[dict], target_b: float = 70) -> dict | None:
    usable = [m for m in models if m["size_b"] and not _SKIP.search(m["id"])]
    if not usable:
        return None
    near = [m for m in usable if 0.85 * target_b <= m["size_b"] <= 1.9 * target_b]
    pool = near or usable
    if near:
        return min(pool, key=lambda m: abs(m["size_b"] - target_b))
    return max(pool, key=lambda m: m["size_b"])
