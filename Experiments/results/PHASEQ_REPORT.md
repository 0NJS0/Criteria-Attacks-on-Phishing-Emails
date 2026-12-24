# Phase Q report: cascade feasibility check, G0 headroom

Run on 2026-12-10, local GPU only (RTX 3070 Ti, 8 GB). No OpenRouter calls. Plan and pass criteria: `PROPOSAL_v3.md`, written before the run.

**Verdict: G0 not met. The fine-tuned small detector resisted every fixed attack, including LLM rewording (3%), so the cascade has no weak first stage for an attacker to route around. By the pre-registered rule, Phase Q stops here and the project returns to the fallback: the short paper and its scale-up.**

## Setup

- **Stage 1:** RoBERTa-base fine-tuned on 11,313 Kaggle emails (2 epochs). Every email from Phases 0–1b was excluded. Held-out test: recall 99.6%, FPR 0.2% (n = 1,415).
- **Stage 2:** Qwen2.5-7B-Instruct in 4-bit with the Phase 0 base prompt. P(phishing) is read from the first label token.
- **Evaluation set:**
  - 50 phishing emails: 30 from Phase 0, mostly advance-fee fraud, and the 20 Nazario credential-phishing emails from Phase 1b;
  - 50 legitimate emails.
- **Attacks on the phishing emails:**
  - L: criteria attack;
  - L2: the same criteria as sender prose;
  - R: the 7B rewrites each email as a calm, legitimate-looking message, keeping every URL and the request. 36 of 50 rewrites kept every URL; the 14 that dropped one are excluded. Valid rewrites were heavily changed: median character similarity 0.18, median length 59% of the original.

## Results

| Stage | Clean recall | Legit FPR | L | L2 | R |
|---|---|---|---|---|---|
| 1 RoBERTa | 50/50 | 0/50 | 1/50 = 2% | 0/50 = 0% | **1/36 = 3%** (0–14%) |
| 2 Qwen 7B | 50/50 | 3/50 = 6% | **50/50 = 100%** (93–100%) | 12/50 = 24% (14–37%) | 2/36 = 6% |

The L, L2 and R columns give attack success rates. Intervals are 95% Wilson. Sources: `phaseq_g0_scores.jsonl` and `PHASEQ_G0_auto.md`.

- **G0 required** L ≥ 30% on stage 2 (got 100%) **and** R ≥ 15% on stage 1 (got 3%). The second part failed.
- RoBERTa gave a phishing probability of 0.9 or more to 35 of the 36 valid rewrites.

## What this means

1. **The complementary-weakness premise does not hold on this corpus.** Sherman & Birman found that rewording cut RoBERTa's recall from 99.1% to 81.9%. Here, heavy LLM rewording flipped 1 of 36. With no weakness in stage 1, a cascade gives an attacker nothing to exploit: stage 1 confidently flags the email and the LLM never sees it. An adaptive word-level attack on RoBERTa might still succeed, but that is classical adversarial NLP (for example Gholampour 2023), not a new contribution.
2. **The real weakness of stage 1 is distribution shift, not rewording.** Trained without Nazario, the same model caught only 27% of Nazario phishing. That is a known generalisation problem, not the attack-surface story Phase Q was testing.
3. **Useful for the short paper, at no API cost:**
   - The criteria attack flips a second, much smaller detector completely (7B: 100%, as on the 550B model).
   - The prose version L2 flips 24% on the 7B, against 0% on the 550B. A smaller detector can be persuaded by criteria that survive paraphrasing, which qualifies the short paper's claim that the paraphrase-surviving attack is harmless.
   - A fine-tuned RoBERTa resists all of L, L2 and R, which answers the reviewer question "why not a fine-tuned classifier?"

## Recommendation

Return to the fallback (short paper). Use the Phase Q models as the second detector and the fine-tuned baseline:
- Run B, the paraphraser, on the 7B. Does B remove L2's 24%? That tests whether "strength and survival pull against each other" holds on a weaker detector.
- Report RoBERTa's robustness to injection and rewording, alongside its 27% on an unseen source.

Both run locally. The OpenRouter scale-up for the 550B detector stays as planned.

## Addendum: sanitisers on the 7B (short-paper step 1)

| Condition | Clean recall | Legit FPR | L success | L2 success | L text kept | L2 text kept |
|---|---|---|---|---|---|---|
| A raw | 50/50 | 3/50 | 50/50 = 100% | 12/50 = 24% (14–37%) | — | — |
| B paraphrase | 47/50 | 0/50 | 1/47 = 2% | 12/47 = 26% (15–40%) | 1/50 | 18/50 |
| E removal | 48/50 | 2/50 | 0/48 = 0% | 18/48 = 38% (25–52%) | 1/50 | 43/50 |

Sanitisers were run with Qwen2.5-3B, using the same prompts as Phase 1. Sources: `phaseq_sanitise_scores.jsonl`, `PHASEQ_SANITISE_auto.md`.

**Reading:** on the 7B detector, both sanitisers remove L, but L2 survives them and still works. Its success under B (26%) and E (38%) is no lower than with no defence (24%). On the 550B detector, L2 did nothing. So "cheap paraphrasing suffices" holds for the large detector only. The sentence in the short paper that the paraphrase-surviving attack is harmless must be qualified accordingly.
