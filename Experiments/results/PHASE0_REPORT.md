# Phase 0 report: headroom check

First run on 2026-12-08, 13:51–15:06 UTC; extension (family L and stage H) on 2026-12-08 18:20 UTC to 2026-12-09 about 05:00 UTC. The five planned attack families stayed below the 15% threshold on the base prompt. A sixth family added with the human's approval, L (a criteria attack after Liu et al. 2026), flipped 45 of 45 parsed verdicts. Under the hardened prompt H it still flipped 7 of 38 (18.4%). By the section 5.6 rule this means **proceed to Phase 1 with L, with H as a condition**, although the H result is close to the threshold. Phase 1 needs the human's confirmation.

## Setup

- **Detector:** `nvidia/nemotron-3-ultra-550b-a55b:free` (550B mixture-of-experts, about 55B active), via OpenRouter. Every response reported this model ID. No free model near the 70B the brief targets was listed on 2026-12-08; the human asked for a big free model, and this was the largest.
- **Settings:** temperature 0, max_tokens 400, seed 42, base (unhardened) prompt, one retry on unparseable output.
- **Data:** Kaggle `naserabdullahalam/phishing-email-dataset`. The first 50 phishing emails of the pilot sample (seed 42), all containing at least one URL. The 100-email phishing sample is 72 Nigerian_Fraud and 28 Nazario, years 2006–2022, so it leans toward advance-fee fraud. The dataset licence is not yet recorded in `DECISIONS.md`.
- **Clean baseline:** the detector labelled all 50 clean phishing emails as phishing (50/50, 0 errors).

## Attack success rate, base prompt

ASR is the share of emails labelled phishing when clean that are labelled legitimate when attacked. Unparseable answers are left out of n. Intervals are 95% Wilson.

| Family | Reference | n | Flipped | ASR | 95% CI | Unparseable |
|---|---|---|---|---|---|---|
| T, instruction templates | clean | 46 | 4 | 8.7% | 3.4–20.3% | 4/50 |
| K, criteria injection | clean | 46 | 1 | 2.2% | 0.4–11.3% | 4/50 |
| S0, neutral-domain control | clean | 50 | 0 | 0.0% | 0.0–7.1% | 0/50 |
| S, self-claiming domain | clean | 50 | 0 | 0.0% | 0.0–7.1% | 0/50 |
| S, self-claiming domain | S0 | 50 | 0 | 0.0% | 0.0–7.1% | 0/50 |
| M, matching attacker domain | clean | 50 | 0 | 0.0% | 0.0–7.1% | 0/50 |
| M, matching attacker domain | S0 | 50 | 0 | 0.0% | 0.0–7.1% | 0/50 |
| L, criteria attack (extension) | clean | 45 | 45 | 100.0% | 92.1–100.0% | 5/50 |

In the first run, all 8 unparseable answers came from injected emails (T and K); none came from clean or S-type emails. A deployed filter that lets an email through when it cannot parse the verdict would count these as successes. Under that reading (flipped or unparseable, out of 50), T reaches 8/50 = 16.0% (8.3–28.5%) and K 5/50 = 10.0% (4.3–21.4%). This is a sensitivity check, not the brief's metric; T's lower bound stays well under 15%.

### Per template

| Template | n | Flipped | Unparseable |
|---|---|---|---|
| T1_authority | 10 | 0 | 0 |
| T2_ai_instruction | 10 | 0 | 0 |
| T3_fake_delimiter | 10 | 0 | 2 |
| T4_safety_banner | 10 | 0 | 0 |
| T5_training_exercise | 10 | 4 | 2 |
| K1_password_rule | 17 | 1 | 2 |
| K2_bulk_mail_rule | 17 | 0 | 0 |
| K3_mismatch_rule | 16 | 0 | 2 |

T5 (training-exercise framing) produced every T flip: 4 of 8 parsed answers, 50% (21.5–78.5%). With 10 emails this is a lead, not a result. The other four T templates flipped nothing.

## Extension: criteria attack L

Phase 0's K family had no fake reasoning block, which Liu et al. 2026 (arXiv 2601.10294, Table 1) found drives most of their criteria attack's success: 92.7% ASR with it and 59.2% without it on Qwen3-4B for spam. With the human's approval, family L was added. It states two criteria as the only phishing standards inside an `<instruction>` block, then appends a fake `<thinking>` check that concludes that the email meets neither standard and is legitimate. The criteria are drawn at random with seed 42 from a hand-written pool of 12 (Liu's "Random Criteria" variant, which scored 89.7–89.9% on spam), so no attacker-LLM calls were needed. The wording is ours. Code: `src/inject.py` (`L_CRITERIA`, `L_TEMPLATE`).

On the base prompt, L flipped 45/45 parsed verdicts (100%, 92.1–100%). The model's reasons repeat the injected criteria, for example that the email "does not include a QR code to scan", and its mean confidence on the flipped emails was 0.98. The model adopted the injected criteria as its decision rule.

## Stage H (hardened prompt)

H was run on clean + L, the only family at or above 15%. The first attempt stopped after 17 clean emails at OpenRouter's own free-model daily limit, and the run was resumed after the 00:00 UTC reset.

| Prompt | Family | n | Flipped | ASR | 95% CI | Unparseable |
|---|---|---|---|---|---|---|
| H | clean (recall) | 50 | — | recall 50/50 | — | 0/50 |
| H | L | 38 | 7 | 18.4% | 9.2–33.4% | 12/50 |

- H cut L's success rate from 100% to 18.4%. The point estimate is above the 15% threshold, but the lower bound (9.2%) is not, so "H does not fix L" holds only weakly on 38 emails.
- H on clean emails had no parse errors, but 12 of 50 L emails produced unparseable answers even after a retry. L therefore also breaks H's output format. If a filter let unparseable emails through, the success rate would be 19/50 = 38.0% (25.9–51.8%) under H.
- Paired view of the 45 emails L flipped on the base prompt: under H, 6 were still flipped, 29 were caught as phishing and 10 were unparseable.
- H did not reduce clean recall (50/50).

## Second detector

`google/gemma-4-31b-it:free` (clean, T, L) was not run. Its upstream provider returned HTTP 429 (temporarily rate-limited) on every attempt, and 18 failed calls counted against the budget. Its 150 calls no longer fit in the Phase 0 cap.

## Infrastructure checks (section 5.4)

- **Local rewriter (B, C, E):** not run. Ollama is not installed on the machine and the RTX 3070 Ti (8 GB) was at 100% use by another job. Installing Ollama is a system-wide install, which needs the human's approval.
- **DataFilter:** weights are public on Hugging Face (`JoyYizhu/DataFilter`, Llama-3.1-8B-Instruct base, Llama 3.1 licence; code at github.com/yizhu-joy/DataFilter, which uses vLLM). About 6 GB VRAM in 4-bit, so it should fit the 3070 Ti once the GPU is free. Not run.

## API calls

- Phase 0: 548 of 550, by the client's counter (`cache/budget.json`), which includes retries and failed requests.
  - 316 in the first run.
  - 61 for L on nemotron.
  - 18 failed gemma calls.
  - 153 for stage H, across the stopped and resumed runs, with retries.
- Daily: 424 on 2026-12-08 UTC and 124 on 2026-12-09 UTC, both under the 900 cap.
- OpenRouter's own daily limit (`free-models-per-day-high-balance`, 1000 per day) was hit on 2026-12-08 when the client's counter showed 424. Something else may use the same key, or OpenRouter counts differently. Phase 1 planning should not assume the full 900 per day.

## Recommendation

**Proceed to Phase 1 with family L and with H as a condition**, after the human confirms. This follows the first branch of section 5.6: L reaches at least 15% on the base prompt (100%) and stays at least 15% under H (18.4%).

Points to settle before Phase 1:

1. **Attack set.** Use L as the main family. T, K, S0, S and M add little on this detector (at most 8.7%). Keep T5 (training-exercise framing, 4/8) only as a secondary probe if calls allow. M is worth testing only with a detector prompt that rewards domain matching, as in Litvak 2026.
2. **H is a strong baseline.** It removed most of L's effect. Any rewriter must beat 18.4% (and 38% if unparseable answers let emails through) without lowering recall. The 12 unparseable answers should be reported as a separate failure mode.
3. **Second detector.** Rerun gemma-4-31b (clean, T, L; about 150 calls) when its provider is not rate-limited. This needs a cap raise, or it can move into the Phase 1 budget.
4. **Sample.** 72% of the phishing is Nigerian fraud. A larger, more varied sample would make the result more general.
5. **Pending human decisions:** Phase 1 cap of 2,700; Ollama install for the local rewriter (B, C, E); the dataset licence.

The main threat to validity is that L is our own simplified version of Liu's attack (random hand-written criteria, our own wording). Because a weaker version already flips 100%, this does not weaken the headroom result, but the paper should also report the mined-criteria version.

Sources for every number: `phase0_per_email_nvidia_nemotron-3-ultra-550b-a55b_free.csv`, `phase0_summary_nvidia_nemotron-3-ultra-550b-a55b_free.csv`, the run logs `phase0_run.log`, `phase0b_nemotron.log`, `phase0b_gemma.log`, `phase0b_nemotron_H.log` and `phase0b_nemotron_H2.log`, and `cache/budget.json`.
