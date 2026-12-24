# Criteria Attacks on LLM Phishing Email Detectors

Code, results and paper source for *Criteria Attacks on LLM Phishing Email Detectors: Cheap Defences and Their Limits on Small Models*.

The study tests a criteria attack (false phishing criteria plus a fake reasoning check) on six LLM phishing detectors (1.5B to 550B parameters) and a fine-tuned RoBERTa classifier. It compares cheap defences (hardened prompt, paraphrasing, instruction removal) and runs a pre-registered adaptive attack against the paraphraser.

## Layout

```
Experiments/           code and results
  config.yaml          every setting (seed 42, sample sizes, model and budget limits)
  requirements.txt
  DECISIONS.md         dated decision log, including the pre-registered rules
  src/                 shared code: data preparation, attacks, prompts, rewriters, metrics, API client
  run_*.py, phaseq_*.py, scale_stats.py   entry points (below)
  results/             all result tables (*_auto.md), per-email verdicts (*.csv, *.jsonl) and phase reports
paper/                 LaTeX source (IEEEtran), bibliography and figures
  figs/make_plots.py   rebuilds the two bar charts from Experiments/results/MATRIX_auto.md
.env.example           the keys the code expects
```

## Dataset

All emails come from the public Kaggle **Phishing Email Dataset** by Naser Abdullah Alam: <https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset>. It merges several older corpora into per-source CSV files. The dataset is **not included in this repository**; `python run_phase0.py --prepare` downloads it into `Experiments/data/raw/` with your own Kaggle key (set `KAGGLE_USERNAME` and `KAGGLE_KEY` in `.env`).

| Role | Sources used | Label used |
|---|---|---|
| Phishing | Nazario, Nigerian_Fraud | 1 |
| Legitimate | Enron, CEAS_08, Ling, SpamAssasin | 0 |
| Not used | label-1 (spam) emails from the four legitimate sources | spam is neither phishing nor legitimate |

Cleaning and sampling (`src/data_prep.py`, `run_scale.py`, `config.yaml`, seed 42): empty bodies and exact-duplicate bodies removed; emails over about 1,500 tokens (characters / 4) removed; phishing emails must contain a URL and date from 2006 or later.

| Set | Phishing | Legitimate |
|---|---|---|
| Main set (all main results) | 120: 72 Nigerian fraud, 48 Nazario | 120: 30 per source |
| Pilot attack screen | first 50 of the main-set phishing emails | none |
| Pilot defence comparison | first 20 phishing | first 20 legitimate |
| Pilot evidence test | the 20 Nazario credential-phishing emails `n000`-`n019` | none |
| Adaptive attack | 40 development / 80 test, split from the 120 phishing emails by source | none |

Twenty of the legitimate emails (`t000`-`t019`) come from the held-out test split of the RoBERTa training data; two of them are longer than 1,500 tokens. RoBERTa itself was trained on 11,313 other emails from the same dataset (`phaseq_stage1.py`), with every pilot email removed by exact match.

Check the dataset's licence before redistributing any emails. No link or domain from any email was opened or resolved during the study.

## Where each paper result comes from

| Paper | File in `Experiments/results/` |
|---|---|
| Table I (pilot attack screen) | `PHASE0_RESULTS_auto_nvidia_nemotron-3-ultra-550b-a55b_free.md`, `PHASE0_REPORT.md` |
| Table II (pilot defences) | `PHASE1A_auto.md`, `PHASE1A_REPORT.md` |
| Pilot evidence test (20 Nazario emails) | `PHASE1B_auto.md`, `PHASE1B_REPORT.md` |
| Table III, Fig. 4 (main results) | `MATRIX_auto.md` (main set), per email in `matrix_per_email.csv` |
| Paired tests and Holm correction | `MATRIX_STATS_auto.md` |
| Table IV (ablation), masking | `MATRIX_auto.md` (ablation and masking sections) |
| Reasoning-first and scoring checks | `ROBUST_auto.md`, `robust_local.jsonl` |
| Table V, Fig. 5 (adaptive attack) | `MATRIX_auto.md` (adaptive section); selection on development emails in `ADAPTIVE_auto.md` |
| RoBERTa training and source hold-out | `phaseq_stage1.json`, `phaseq_stage1_no_Nazario.json`, `PHASEQ_REPORT.md` |

Emails are identified by id (`p000`-`p099`, `n000`-`n019` phishing; `l000`-`l099`, `t000`-`t019` legitimate). The ids are rebuilt deterministically from the public dataset by the `--prepare` steps below.

## Setup

```bash
cd Experiments
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp ../.env.example ../.env    # then add your OpenRouter and Kaggle keys
```

Local models run with `transformers` on one GPU (the 7B and 8B in 4-bit; an 8 GB card is enough). Hosted detectors go through OpenRouter; the scripts cache every response and enforce the daily and per-phase request caps in `config.yaml`.

## Reproducing

Every step is resumable. Run from `Experiments/`, in this order:

```bash
# Data and pilot (550B detector)
python run_phase0.py --prepare && python run_phase0.py --model nvidia/nemotron-3-ultra-550b-a55b:free
python run_pilot.py --rewrite && python run_pilot.py --detect && python run_pilot.py --report
python run_phase1b.py --prepare && python run_phase1b.py --rewrite && python run_phase1b.py --detect && python run_phase1b.py --report

# Fine-tuned RoBERTa
python phaseq_stage1.py --data && python phaseq_stage1.py --train && python phaseq_stage1.py --train --holdout Nazario

# Main set, rewrites, adaptive candidates
python run_scale.py --prepare && python run_scale.py --rewrite
python run_adaptive.py --candidates && python run_adaptive.py --rewrite dev
python run_adaptive.py --score dev Qwen/Qwen2.5-7B-Instruct
python run_adaptive.py --score dev ibm-granite/granite-3.3-8b-instruct
python run_adaptive.py --select && python run_adaptive.py --rewrite test

# One protocol for every detector (main set, masking, ablation, adaptive test set)
python run_matrix.py --local Qwen/Qwen2.5-1.5B-Instruct     # and 3B, 7B, ibm-granite/granite-3.3-8b-instruct
python run_matrix.py --roberta
python run_matrix.py --api nvidia/nemotron-3-ultra-550b-a55b:free,nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free
python run_matrix.py --report
python scale_stats.py --matrix

# Robustness checks (reasoning first, generative scoring)
python run_robust.py --gen Qwen/Qwen2.5-7B-Instruct --mode think   # and --mode gen, and Granite
python run_robust.py --report

# Figures
cd ../paper && python3 figs/make_plots.py
```

The free Nemotron Ultra 550B endpoint was withdrawn in December 2026, so its runs cannot be repeated; its verdicts are kept in `matrix_per_email.csv` and the other result files.

## What is not included, and why

- **The dataset itself**: neither the Kaggle download nor the sampled emails are included (licence not confirmed; the emails contain real names and addresses). See [Dataset](#dataset) for how to get them.
- **Attacked emails and rewrites** (`Experiments/data/`): not released, as stated in the paper's ethics section. The code rebuilds them from the public dataset.
- **Raw API cache** (`Experiments/cache/`): it contains the full attacked emails sent to the hosted models. The verdicts it produced are in `results/`.
- **Run logs** and the API key file (`.env`).

