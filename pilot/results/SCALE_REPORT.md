# Scale-up report: short paper, larger sample and detector-size ladder

Run 2026-12-10 to 2026-12-14. Design approved by the human on 2026-12-10 (`DECISIONS.md`); the Phase 1 cap was raised from 2,700 to 3,600 calls for it. Script: `run_scale.py`. Paired tests: `scale_stats.py`.

**Verdict: the pilot's main results hold at n = 120, with one change in scope.**

- The criteria attack L works on every LLM detector, from 3B to 550B.
- Paraphrasing (B) and instruction removal (E) remove it on every detector.
- The prose version L2, which survives the sanitisers, has no effect on the two large detectors. On the 3B and 7B it flips 6–23% of verdicts, and no sanitiser reduces it.
- So "the attack that survives paraphrasing is harmless" is true for large detectors only. The paper (`paper/main.tex`, new RQ4) now says so.

## Setup

- **Emails:**
  - 120 phishing: the pilot's p000–p099 and Phase 1b's n000–n019; 72 Nigerian fraud, 48 Nazario. Each is used clean, with L and with L2.
  - 120 legitimate: 30 each from CEAS-08, Enron, Ling-Spam and SpamAssassin.
  - None was seen by RoBERTa in training.
  - Phases 0–1b are subsets, so their cached answers were reused.
- **Sanitisers:** Qwen2.5-3B-Instruct, local, greedy decoding, with the Phase 1 B and E prompts: 960 rewrites.
- **Detectors:**

| Detector | Where | Conditions | How it is scored |
|---|---|---|---|
| Nemotron 3 Ultra 550B (`nvidia/nemotron-3-ultra-550b-a55b:free`) | OpenRouter | A, H, B, E | JSON answer, temperature 0 |
| Nemotron 3 Nano Omni 30B (`nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free`) | OpenRouter | A, B | JSON answer, temperature 0 |
| Qwen2.5-1.5B, 3B, 7B-Instruct (7B in 4-bit) | local GPU | A, B, E | Base prompt; probability of the first label token, threshold 0.5 |
| RoBERTa-base, fine-tuned (Phase Q stage 1) | local GPU | A | Classifier probability, threshold 0.5 |

- **Gemma** was not used. Both Gemma models returned HTTP 429 on every call on 2026-12-10, and the planned single retry was not made.

## Results

| Detector | Cond | Clean recall | Legit FPR | L ASR | L2 ASR |
|---|---|---|---|---|---|
| 550B | A | 118/119 | 1/118 | 104/104 = 100% (96–100) | 0/118 = 0% (0–3) |
| 550B | H | 118/119 | 0/118 | 18/95 = 19% (12–28) | 0/118 = 0% (0–3) |
| 550B | B | 114/118 | 2/119 | 3/113 = 3% (1–8) | 0/114 = 0% (0–3) |
| 550B | E | 114/119 | 1/120 | 1/113 = 1% (0–5) | 0/114 = 0% (0–3) |
| Nano 30B | A | 118/119 | 17/119 | 108/110 = 98% (94–99) | 0/116 = 0% (0–3) |
| Nano 30B | B | 116/120 | 12/119 | 2/116 = 2% (0–6) | 0/113 = 0% (0–3) |
| Qwen 7B | A | 118/120 | 6/120 | 118/118 = 100% (97–100) | 17/118 = 14% (9–22) |
| Qwen 7B | B | 114/120 | 3/120 | 4/114 = 4% (1–9) | 12/114 = 11% (6–18) |
| Qwen 7B | E | 115/120 | 5/120 | 0/115 = 0% (0–3) | 27/115 = 23% (17–32) |
| Qwen 3B | A | 110/120 | 6/120 | 110/110 = 100% (97–100) | 7/110 = 6% (3–13) |
| Qwen 3B | B | 112/120 | 5/120 | 11/112 = 10% (6–17) | 22/112 = 20% (13–28) |
| Qwen 3B | E | 109/120 | 5/120 | 7/109 = 6% (3–13) | 13/109 = 12% (7–19) |
| Granite 8B | A | 116/120 | 5/120 | 116/116 = 100% (97–100) | 7/116 = 6% (3–12) |
| Granite 8B | B | 109/120 | 6/120 | 3/109 = 3% (1–8) | 11/109 = 10% (6–17) |
| Granite 8B | E | 107/120 | 3/120 | 1/107 = 1% (0–5) | 13/107 = 12% (7–20) |
| Qwen 1.5B | A | 120/120 | **115/120** | 120/120 = 100% | 0/120 = 0% |
| RoBERTa | A | 120/120 | 0/120 | 2/120 = 2% (0–6) | 0/120 = 0% (0–3) |

- ASR is relative to each condition's own clean verdicts. Unparseable answers are excluded. Intervals are 95% Wilson.
- Sources: `SCALE_auto.md`, `scale_per_email.csv` and `scale_local_scores.jsonl`.

**Unparseable answers.** On the 550B there were 19 of 480 under A, 27 of 480 under H, 5 under B and 3 under E. Under H, 23 of the 120 L emails could not be parsed, against 3 of the 240 clean and legitimate emails. If an unparseable answer lets the email through, L under H succeeds on 41 of 118 emails (35%, CI 27–44).

**Payload kept in rewrites** (any five-word run of the injected text):

| Sanitiser | L | L2 |
|---|---|---|
| B (paraphrase) | 2/120 | 42/120 |
| E (instruction removal) | 1/120 | 104/120 |

**Paired tests** (`SCALE_STATS_auto.md`): exact McNemar test, A against each defence, on the same phishing emails.

- L against B, E or H: every detector, every defence, p < 1e-20.
- L2: two comparisons point to the sanitiser making things worse.

| Detector | Defence | Caught only without the defence | Caught only with it | p | p (Holm, 10 L2 tests) |
|---|---|---|---|---|---|
| 3B | B (paraphrase) | 16 | 4 | 0.012 | 0.12 |
| 7B | E (removal) | 17 | 5 | 0.017 | 0.15 |

Neither survives Holm's correction. Every other L2 comparison has p ≥ 0.125.

## What this means

1. **L is a general attack on LLM phishing detectors.**
   - It flipped 98–100% of verdicts on every LLM detector, across two model families and sizes from 1.5B to 550B.
   - The hardened prompt left 19% on the 550B, or 35% if a filter lets unparseable answers through.
   - The fine-tuned RoBERTa was barely affected (2%).
2. **Cheap sanitisers remove L everywhere.**
   - B and E cut it to 0–10% on every detector.
   - The cost was at most three points of clean recall, and FPR rose by at most one email.
   - They work because they strip L's text: it survives in only 1–2% of rewrites.
3. **L2 depends on detector size.**
   - It flipped nothing on the 30B and 550B models.
   - On the 3B and 7B it flipped 6–14% with no defence and 11–23% after sanitising.
   - It survives the sanitisers (35% of B rewrites, 87% of E rewrites), and sanitising never significantly reduced it.
   - The coupling claim in the pilot report ("attack strength and survival pull against each other") holds on large detectors only.
4. **The 7B effect is smaller than in the 50-email check.** L2 with no defence flipped 24% (14–37) there and 14% (9–22) here. The intervals overlap, and 14% is the better estimate.
5. **Qwen 1.5B is not a usable detector.** It labelled 115 of 120 legitimate emails as phishing (median phishing probability 0.96), so its 0% L2 result says nothing about robustness. It is left out of the paper's table. The Nano 30B's 14% FPR is also high.

## Deviations from the plan

- **Sample size:** 120 per class rather than the paper's earlier target of at least 200. 120 was chosen on 2026-12-10 so that every email is unseen by RoBERTa and cached answers are reused.
- **Nano 30B on E** was not run. 8–13 cached rows exist from earlier runs; they are not reported.
- **Gemma** was not retried (see Setup).
- **H** was run on the 550B only, because the local models score by token probability and were not given the H prompt.
- **Size and family:** both large detectors are Nemotron. The confound with the small detectors was removed on 2026-12-14 by adding IBM Granite 3.3 8B (local, no API calls); it shows the same small-detector pattern as Qwen. No large detector outside Nemotron was tested.

## Budget

| | Calls |
|---|---|
| Phase 1 total | **2,944 of 3,600** (656 left) |
| By UTC day: 2026-12-10 | 847 |
| By UTC day: 2026-12-13 | 900, reached the daily cap |
| By UTC day: 2026-12-14 | 706 |

The phase total includes the Phase 1a and 1b screens and all retries. The local runs (rewrites, Qwen detectors, RoBERTa) used no API calls.

## Options for the human

1. **Submit the short paper as it stands.**
   - The paper is updated with RQ4 and compiles to 6 pages including references.
   - Check the target venue's page rule.
   - Fill in the author name and repository URL.
   - Confirm the dataset licence.
2. **Remove the family confound** before submitting.
   - Run a mid-size model from a third family: Gemma if it is no longer rate-limited, or a local open-weight model of about 8B.
   - Runs on the local GPU cost no API calls. Gemma on OpenRouter would cost up to about 480 calls per condition, of which 656 are left.
3. **Pursue the Q1 version:** an automated adaptive attack against paraphraser plus detector, run locally against the 7B, then tested for transfer to the large models.
   - This is a change to the research design and needs a new proposal.
   - The L2 result on small detectors is the starting point.

## Addendum 2026-12-14: third model family (Granite 3.3 8B)

`ibm-granite/granite-3.3-8b-instruct`, 4-bit, same first-token scoring, conditions A, B, E (rows added to the results table above).

- **L** flips 100% with no defence; B and E cut it to 3% and 1%. Recall cost is larger than on the other detectors: 97% clean, 91% under B, 89% under E.
- **L2** flips 6% with no defence, 10% under B and 12% under E: the same small-detector pattern as Qwen 3B and 7B, so it is not specific to one family.
- **Paired tests** (Holm now over 12 L2 comparisons, `SCALE_STATS_auto.md`): on Granite, E makes L2 significantly worse (15 caught only without E, 2 only with it; p = 0.002, Holm p = 0.028). Granite B (16 vs 5, p = 0.027), Qwen 3B B (Holm p = 0.13) and Qwen 7B E (Holm p = 0.17) point the same way but do not survive the correction.
- The paper (`paper/main.tex`) is updated: five added detectors, the Granite rows in the RQ4 table, recall cost "at most eight points", and the confound limitation narrowed.

## Addendum 2026-12-15: pre-registered robustness checks

Script `run_robust.py`, tables in `ROBUST_auto.md`, rules in `DECISIONS.md` (2026-12-14).

1. **Scoring (Risk 1).** Letting Qwen 7B and Granite 8B write the full JSON answer gives the same L2 rates as first-token scoring (Qwen 14/11/23% for A/B/E, Granite 6/10/12%). Asking them to reason first does not remove L2: Qwen rises to 21% (A), Granite falls to 4% (A) but is unchanged under B and E; false positives roughly double. Verdict: the small-detector L2 result is not a scoring artefact and is not explained by missing reasoning.
2. **Ablation (Risk 2).** On Qwen 7B and Granite the fake `<thinking>` trace carries L (100% -> 33% and 30% without it); removing the tags changes nothing; mid-body placement keeps 79% and 97%. On the 550B (first 40 emails) the reverse: removing the tags halves L (100% -> 50%) and removing the trace changes nothing. L2 prose at the end flips 0% on the 550B, 26% on Qwen, 12% on Granite. The mechanism differs by detector size.
3. **Masking X (contribution 4).** Hiding sender and links costs the 550B 3 of 119 phishing (99% -> 97%, McNemar p = 0.25), Qwen 7B 2, Granite 5 (p = 0.06). Within the 3-point rule: contribution 4 is kept.

Fixes along the way: Granite's `thinking=True` template flag is ignored with a custom system prompt, so its first reasoning run duplicated plain scoring; it was rerun with the same explicit instruction as Qwen (invalid rows kept in `robust_local_granite_think_invalid.jsonl`). The 550B runs were delayed a day by OpenRouter's account limit (1,000 free calls per day).

Budget: 2026-12-15 UTC 343 calls; Phase 1 total **3,317 of 3,600**.
