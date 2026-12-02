# equity_audit: a pretraining-free linguistic-equity audit
This is the code for *Auditing Linguistic Equity in Maternal-Health AI from Low-Resource African Languages to the Global South*. It audits any parallel corpus stored as a **row-aligned sheet** (one row per item, one column per language). It runs on a single CPU core and uses no pretrained models.

<img width="305" height="269" alt="Screenshot 2026-12-02 at 23 10 07" src="https://github.com/user-attachments/assets/c358bcd4-08e2-476c-aaca-04cac8339e6c" />


## Quick start
```bash
pip install -r requirements.txt
python run_audit.py --data Maternal_Multlingual_Dataset_Uganda_2026.xls --out outputs

# optional second corpus (CC0): https://github.com/tico-19/tico-19.github.io -> data/tico19-testset.zip
python run_audit.py --data Maternal_Multlingual_Dataset_Uganda_2026.xls --out outputs \
    --tico tico19-testset --tico-langs Swahili Luganda Hausa Zulu French Amharic
python -m pytest tests        # fast unit tests
```
The full run (three corpus versions × five splits) takes about 10 minutes on one core. It writes:

| File | Contents |
|---|---|
| `outputs/results.json` | every number in the paper |
| `outputs/numbers.tex` | the same numbers as LaTeX macros, which the paper `\input`s |
| `outputs/figures/*.pdf` | all paper figures |

## Pipeline
| Stage | Module | What it does |
|---|---|---|
| 1 Data | `data.py` | Loads the sheet. Repairs Mac Roman mojibake. Flags non-answers (placeholders such as "Repeated", "[No answer provided…]", editorial notes, generated filler). Builds three corpora: **gold** (row-aligned), **released** (blank cells dropped, then paired by list position) and **repaired**. |
| 2 Integrity | `integrity.py` | Reports blank cells per language and category. Measures index drift in the positional export. Blindly re-aligns the target language to a related **bridge** language (Runyankore→Luganda) by monotonic dynamic programming over shared character n-grams. Scores that repair against the gold rows. |
| 3 Features | `features.py` | Per-language character 2–5-gram TF-IDF, reduced to a 128-d truncated SVD and L2-normalised. |
| 4 Alignment | `alignment.py` | Orthogonal Procrustes and CL-SPA (Sinkhorn-refined Procrustes) into English space. Reports P@1, P@5 and MRR against **all** English items, with a translation-budget curve. |
| 5 Equity | `equity.py` | Linguistic Equity Score (completeness, richness, alignment) with bootstrap CIs. Also reports a variant without the richness term. |
| 6 Transfer | `transfer.py` | In-language classifiers, plus leakage-free zero-shot transfer: the classifier and the map never see the test pairs. |
| 7b Topic fidelity | `alignment.topic_fidelity`, `stats.topic_effects` | P@1 per topic and language. A logistic regression (topic + log length + digits + language) checks whether topic gaps are only a matter of sentence length. |
| 7d Stress test | `alignment.corruption_curve` | Trains on 0–90% mispaired anchors (shifted 1–32 rows, or random) and evaluates on clean held-out pairs. |
| 7c Extra corpora | `corpora.py` | TICO-19 loader: aligned by `stringID`, with its 31 source documents mapped to 7 topics. |
| 7 Topics/stats | `topics.py`, `stats.py` | NMF topic network (TPCEN) as a diagnostic, and Kruskal–Wallis richness tests with Holm correction. |
| 8 Report | `pipeline.py`, `figures.py` | `results.json`, `numbers.tex` and figures. |

## Using it on another corpus
Supply a sheet with columns `Category`, `Question` and one column per language. Then set `languages`, `pivot`, `bridge` and `repair_target` in `equity_audit/config.py`. The bridge must be a language that is correctly aligned with the pivot and closely related to the target.

## Data note
The earlier `maternal_multilingual_dataset.py` release stored each language as a list with blank cells removed, and paired items by list index. In four categories this misaligns most Runyankore answers. Always pair by sheet row (`row_id`), never by position.
