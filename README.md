# Adaptive Phishing Website Detection under Dataset Aging

Course project for **CS 9833 – Machine Learning in Cybersecurity** (Western University, Fall 2026)
by **Ryan Jang** and **Shreya Desamsetty**. The full paper (IEEE format, LaTeX source) is in [`report/`](report/).

## Summary

Phishing detectors trained on public benchmarks learn the attacker behaviour of the period in which the
data was collected, so their accuracy can quietly erode as attacks and legitimate web conventions change.
This project builds and evaluates an **adaptive, URL-only phishing detector** that combines lexical URL
features with **feed-verified user reports** and a **guarded, periodic retraining** loop.

- **Models:** Random Forest and XGBoost, trained on historical data
  (Mendeley web page phishing dataset, ~2020; PhiUSIIL, ~2024).
- **New test set:** 49,964 URLs from 2025–2026 (phishing from PhishTank, legitimate sites from the Tranco top list),
  collected with our own daily/weekly collector.
- **Two feature views:** a *host* view (54 hostname-only features, the headline model) and a *full* view
  (host + path/query/scheme). The full view scores higher but partly by exploiting dataset shortcuts
  (legitimate URLs in the sources are almost all bare `https` domains), so the host view is used for deployment.

### Key findings
| Experiment | Result |
|---|---|
| **E1 – dataset aging** | The host-view RF's false-positive rate rises about 4× on newer legitimate domains (0.039 → 0.166). Recall drops sharply during campaign waves: in a 2026Q1 QR-code redirector wave, static XGBoost F1 fell to 0.713. |
| **E2 – static vs. periodically retrained** | Quarterly retraining on earlier quarters' labeled data improved F1 in every evaluated quarter (2026Q1 XGBoost F1: 0.713 → 0.922). |
| **E3 – poisoning through fake user flags** | With up to 50% fake flags, an aggregate F1/FPR promotion guard did *not* catch targeted poisoning, while verification (only accepting flags that appear in a trusted phishing feed) excluded every fake flag. |

The system also ships as a working tool: a CLI detector, a small local web page, a local JSON API, and a
Chrome (Manifest V3) extension that checks every page you open and lets you report suspicious sites.

## System overview

```
PhishTank / Tranco ──► Collector ──► datasets (preprocess) ──► features (frozen v1 extractor)
                                                                     │
                                                                     ▼
                         ml/train_evaluate.py ──► models (RF / XGBoost) ──► detector.py
                                                                     ▲          │
   Chrome extension / app.py ──► "Report" ──► flagging/flags.db ─────┘          ▼
        (user flags)               verify_flags.py ─► retrain.py (guarded promotion)
```

## Repository structure and file descriptions

### `Collector/` – data collection
| File | Description |
|---|---|
| `Collect.py` | Downloads a daily snapshot of PhishTank's online-valid phishing URLs and a weekly Tranco top-1M list; merges PhishTank snapshots into a master list with `first_seen` / `last_seen` dates. |
| `data/processed/phishtank_master.csv` | PhishTank snapshot of 6 Nov 2026 used in the paper (48,842 entries). |

### `datasets/` – preprocessing and dataset analysis
| File | Description |
|---|---|
| `inspect_dataset.py` | Quick inspection of the raw datasets (ARFF/CSV/pickle): auto-detects label, URL and date columns and writes `inspection_report.txt`. |
| `inspection_report.txt` | Output of the dataset inspection. |
| `Preprocess.py` | Unifies labels (1 = phishing, 0 = legitimate), normalizes and de-duplicates URLs, adds `source` / `era` columns and a fixed stratified train/test split; produces `urls_combined.csv`. |
| `build_newdata.py` | Builds the 2025–2026 test set: PhishTank phish submitted on/after 2025-01-01 plus legitimate Tranco domains (excluding hosts seen in phishing). |
| `analyze_quarter_hosts.py` | Finds the dominant phishing hosts per quarter and checks how often QR-code services (`qrco.de`, `q-r.to`, `ead.me`) appear in training data; explains the 2026Q1 recall drop. |
| `processed/urls_combined.csv` | Cleaned training pool (Mendeley + PhiUSIIL) with `label`, `source`, `era`, `split`. |
| `processed/newdata_test.csv` | Cleaned new test set (PhishTank 2025–26 + Tranco). |
| `results/e1_*.csv` | Output of `analyze_quarter_hosts.py`. |
| `*_runner.ipynb` | Google Colab notebooks that run the scripts above. |

### `features/` – URL feature extraction
| File | Description |
|---|---|
| `features.py` | Frozen v1 URL-only feature extractor used for every data source. Provides the `host` and `full` views, entropy/character statistics, brand-impersonation, free-hosting/shortener and TLD features, plus `explain()` for human-readable reasons. |
| `extractor_v1.py` | Adapter that exposes `extract_features(url)` (never raises) for the extractor test harness. |
| `build_features.py` | Turns the processed CSVs into feature matrices (`base_*.pkl`, `new_*.pkl`) and fits the TLD vocabulary on training URLs only; assigns quarters to new data. |
| `test_extractor.py` | Test harness for any extractor: robustness on malformed inputs ("torture tests"), consistent keys, no leakage of forbidden dataset shortcut columns, optional run on real data. |

### `flagging/` – user reports
| File | Description |
|---|---|
| `flags.db` | SQLite database that stores the URLs users have flagged (via the extension, `app.py` or `detector.py --report`) and their verification status. |
| `flag_store.py` | SQLite store for user-reported URLs (statuses: `pending`, `verified`, `rejected`, `unverified`); CLI to add / list / show stats. |
| `verify_flags.py` | Verifies pending flags: `verified` if listed by PhishTank or OpenPhish, `rejected` if the host is a top Tranco site with no feed listing, otherwise `unverified` (re-checked later). Defends against fake reports. |
| `*_runner.ipynb` | Colab notebooks for the flagging scripts. |

### `ml/` – models, detector and deployment
| File | Description |
|---|---|
| `models.py` | Classifier factory (Random Forest, XGBoost with a fallback) and shared metrics (accuracy, precision, recall, F1, FPR, AUC). |
| `features.py`, `build_features.py` | Copies of the feature extractor / matrix builder so scripts can run from `ml/`. |
| `train_evaluate.py` | Trains and evaluates RF and XGBoost: in-distribution test, cross-dataset test (Mendeley ↔ PhiUSIIL), and static model on new data; saves models. `--view host|full`. |
| `update_experiment.py` | E2: static model vs. a model retrained each quarter on all earlier new data ("train on past, test on future"). |
| `make_report.py` | Generates figures and markdown tables from the result CSVs. |
| `common.py` | Shared paths and model-bundle helpers (promote best static model to `models/current`, load the Tranco allow-list). |
| `detector.py` | `PhishingDetector` class + CLI: returns verdict, phishing probability, risk level, warning text and plain-language reasons; uses a Tranco top-10k allow-list. |
| `retrain.py` | Guarded retraining: adds verified flags plus an equal number of fresh Tranco domains, retrains, and promotes the new model only if benchmark F1 does not drop and FPR does not rise by more than 0.5 pt. |
| `app.py` | Minimal local web page (standard library only) to check a URL and report it. |
| `api.py` | Local JSON API on `127.0.0.1:8765` (`/health`, `/check`, `/report`) used by the browser extension; only accepts extension origins and hot-reloads newly promoted models. |
| `extension/` | Chrome MV3 extension "Phishing Guard": `background.js` (checks each tab via the API, sets the badge), `content.js` (warning banner), `popup.html/js` (score, reasons, *Report this site*), `config.js`, `manifest.json`, icons. |
| `EXTENSION.md` | Setup and usage guide for the extension and local API. |
| `ml_pipeline_runner.ipynb` | Colab notebook that runs the ML pipeline. |

### `experiments/`
| File | Description |
|---|---|
| `run_e1_aging.py` | E1: trains on old data (per source and combined, seeds 42/43/44) and compares in-distribution vs. 2025–26 performance, overall and per quarter. |
| `run_e3_poisoning.py` | E3: simulates data poisoning through fake user flags and compares defenses (none, promotion guard, feed verification, both). |
| `*_runner.ipynb` | Colab notebooks for the experiments. |

### `results/` – final results used in the paper
Metrics tables (`metrics_host.csv`, `metrics_full.csv`, `tables.md`), E1 (`e1_summary.csv`, `e1_by_quarter.csv`),
E2 (`update_experiment_*.csv`), E3 (`e3_results.csv`), feature importances and figures (`*.png`).

### `report/`
LaTeX source of the paper (`main.tex`), cover page (`cover.tex`, `cover.pdf`) and figures (`figs/`).

## Getting started

Requirements: Python 3 with `numpy`, `pandas`, `scikit-learn`, `xgboost`, `joblib`, `matplotlib` (and `requests` for the collector).
Reported results were produced on Google Colab (Python 3.13, xgboost 3.4.1).

##Personal Contribution

1. Division of responsibilities
   
Person 1 (Ryan) : Dataset management and model adaptability

Primary focus: Addressing dataset aging and implementing the user-assisted updating mechanism.

1. Dataset collection and comparison

•	Collect phishing website datasets from Mendeley Data, PhishTank, and the UCI Machine Learning Repository.

•	Compare datasets based on size, features, collection dates, label quality, and class distribution.

•	Identify the most suitable dataset or combination of datasets for the project.

3. Data preprocessing
   
•	Clean the selected datasets.

•	Remove duplicate and incomplete records.

•	Handle missing values and ensure consistent feature formats.

•	Prepare training and testing datasets.

5. Dataset aging analysis
   
•	Investigate how the age of a dataset affects phishing detection performance.

•	Perform chronological data splitting to evaluate the model on newer phishing samples.

•	Compare performance using older and newer data.

7. User-assisted phishing reporting

•	Implement a feature that allows users to flag suspicious or phishing websites.

•	Collect the reported URLs.

•	Verify reported websites using trusted phishing intelligence sources before adding them to the dataset.

9. Periodic model updating
    
•	Add verified new samples to the training dataset.

•	Implement periodic model retraining.

•	Compare the performance of the original model with the updated model.


Person 2 (Shreya) : Machine learning and phishing detection

Primary focus: Developing and evaluating the machine learning-based detection component.

1. Feature analysis and extraction
   
•	Identify relevant features for phishing website detection.

•	Extract and prepare the features required by the selected datasets.

•	Ensure feature consistency across datasets.

3. Classifier implementation
   
•	Implement the Random Forest (RF) classifier.

•	Implement the XGBoost classifier.

•	Train both classifiers using the prepared datasets.

5. Model evaluation
   
•	Evaluate both classifiers using:

o	Accuracy

o	Precision

o	Recall

o	F1-score

o	False positive rate

•	Compare their performance and identify the more suitable classifier.

7. Phishing detection component
   
•	Develop the detection mechanism that classifies websites as phishing or legitimate.

•	Integrate the selected classifier into the detection system.

•	Display detection results and warnings to users.

9. Model integration
    
•	Integrate the detection component with Person 1's updated dataset and retraining mechanism.

•	Ensure that newly trained models can be used by the detection system.

Shared responsibilities

Both members will work together on:

•	Literature review and identification of research gaps.

•	Defining the problem statement and proposed solution.

•	Designing the overall system architecture.

•	Integrating the individual modules.

•	Testing and validating the complete system.

•	Analyzing experimental results.

•	Preparing the research paper, presentation, and demonstration.


```bash
pip install numpy pandas scikit-learn xgboost joblib matplotlib requests

# 1. Build feature matrices (writes ml/cache or features/cache; not included, ~180 MB)
python features/build_features.py

# 2. Baseline metrics and E2 (run from ml/)
cd ml
python train_evaluate.py --view host      # and --view full
python update_experiment.py --view host
cd ..

# 3. Experiments
python experiments/run_e1_aging.py
python experiments/run_e3_poisoning.py

# 4. Detection
python ml/detector.py "http://example.com/login"
python ml/app.py          # local web page on http://localhost:8000
python ml/api.py          # local API for the Chrome extension (see ml/EXTENSION.md)

# 5. Guarded retraining from user flags
python flagging/verify_flags.py
python ml/retrain.py
```

Seeds: model seed 42 (E1 also uses 43 and 44); the train/test split is fixed.

## What is not included

- **Trained models and feature caches** (`ml/models/`, `ml/cache/`): too large for GitHub (the RF model alone is ~196 MB). Regenerate with steps 1–2 above.
- **Raw public datasets** – download them from the original sources:
  UCI Phishing Websites; Mendeley *Web page phishing detection* (Hannousse & Yahiouche);
  UCI *PhiUSIIL Phishing URL Dataset* (Prasad & Chandra). Place them under `datasets/` as referenced in `Preprocess.py`.
- **Raw daily PhishTank snapshots and Tranco lists**: omitted for size. `Collect.py` downloads current ones
  (a new download will not reproduce the 6 Nov 2026 snapshot exactly). `build_newdata.py` and `verify_flags.py`
  expect copies in `datasets/newdata_input/`.

## Notes and limitations

- Only the URL string is analysed (no page content, no WHOIS), so look-alike pages on clean-looking domains can be missed.
- The host-view model still has roughly 15% false positives on new legitimate sites; very popular sites are covered by the allow-list.
- E3 is a simulation: fake flags are assumed never to appear in a phishing feed, and 70% of honest flags are assumed to be feed-listed.
- The browser extension sends visited URLs only to the API on your own machine (`127.0.0.1`).
- This repository is for research and education. Do not visit or enter data on real phishing pages.
