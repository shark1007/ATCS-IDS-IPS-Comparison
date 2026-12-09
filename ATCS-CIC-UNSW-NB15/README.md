# ATCS CIC-UNSW-NB15

This coursework project trains and evaluates a Random Forest to classify CIC-UNSW-NB15 network flows as benign or malicious. Follow stages 4.1–4.6 to reproduce the baseline and generate the offline IDS/IPS simulation log.

## 1. Clone and install

Install Git and **64-bit CPython 3.11.5** to match the Windows reference run. On Windows, select `Add python.exe to PATH` in the installer and open a new PowerShell window. [Python 3.11.5 downloads](https://www.python.org/downloads/release/python-3115/)

Clone the repository and enter its folder.

```sh
git clone https://github.com/Lam44100/ATCS-CIC-UNSW-NB15.git
cd ATCS-CIC-UNSW-NB15
```

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Once the prompt shows `(.venv)`, install and check the dependencies.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt "gdown==6.5.2"
.\.venv\Scripts\python.exe -m pip check
```

**macOS or Linux (Bash or Zsh)**

```sh
python3.11 -m venv .venv
source .venv/bin/activate
```

Once the prompt shows `(.venv)`, install and check the dependencies.

```sh
./.venv/bin/python -m pip install -r requirements-lock.txt "gdown==6.5.2"
./.venv/bin/python -m pip check
```

The install commands use the Python executable inside `.venv`. The lock file pins the packages from the Windows reference run. The extra `gdown` package downloads the dataset from Google Drive. If you open a new terminal, return to the repository folder and activate `.venv` again before continuing.

## 2. Get the dataset

Run the dataset setup from the repository root with `.venv` active.

```sh
python ./dataset/prepare.py --drive-folder "https://drive.google.com/drive/folders/1mZN34FYzSQGj2CfyCy5JafWraXrPLLwc?usp=sharing"
```

[dataset/prepare.py](dataset/prepare.py) creates `dataset/raw/`, downloads the three CSVs, and verifies their SHA-256 hashes. The three files total about **1.97 GiB**. A repeat run reuses files that already match.

If you already have all three CSVs in a local or synced folder, pass its path with `--source-dir`. To verify files already in `dataset/raw/`, run `python ./dataset/prepare.py`. [Official UNB dataset](https://www.unb.ca/cic/datasets/cic-unsw-nb15.html)

| File | What it is used for | Reference SHA-256 |
| --- | --- | --- |
| `Data.csv` | Required flow data for stage 4.2. | `60d55f4f8f1e72bdfa2e0c1c74c03ac301bd880af321fdad1ba453950a7aa16a` |
| `Label.csv` | Required labels for stage 4.2. | `5b2fcf31dc2d03ac6a07f8791858e55d86306f05442c3a4528bcc67301956a56` |
| `CICFlowMeter_out.csv` | Full flow inspection in stage 4.1. | `025a94239f29521e154be3a65d65268404d4c58600b66b94a4235eae87dbd8b5` |

`Readme.txt` is an optional label reference for stage 4.1. Stage 4.2 uses the first two CSVs and pairs rows by position.

## 3. Run the six stages

Run from the repository root with `.venv` active. Keep a single pair of quotes around filenames with spaces.

```sh
python './scripts/4.1 Dataset Inspection.py'
python './scripts/4.2 Data Integration and Cleaning.py'
python './scripts/4.3 Feature Preparation.py'
python './scripts/4.4 Model Training.py'
python './scripts/4.5 Model Evaluation.py'
python './scripts/4.6 – IDS Simulation.py'
```

| Stage | What to expect |
| --- | --- |
| 4.1 Inspect | Reports 447,915 rows each in `Data.csv` and `Label.csv`. With the optional flow CSV, it also reports 3,540,241 flow rows. |
| 4.2 Integrate and clean | Saves 447,915 labeled records in `dataset/processed/unsw_binary.pkl`, with 358,332 benign and 89,583 malicious records. |
| 4.3 Prepare features | Saves arrays for 358,332 training rows and 89,583 test rows with 76 features in `dataset/processed/`. |
| 4.4 Train | Saves a 50-tree Random Forest in `models/random_forest_unsw.joblib` and a training summary in `results/unsw_training_summary.json`. |
| 4.5 Evaluate | Saves `unsw_evaluation.json`, `unsw_confusion_matrix.png`, `unsw_roc_curve.png`, and prediction arrays in `results/`. |
| 4.6 Simulate | Logs 89,583 decisions in `results/unsw_ids_ips_simulation_log.csv` and saves `results/unsw_ids_ips_simulation_summary.json`. |

## 4. Compare your results

The pipeline uses a fixed random seed for the data split and model training. Compare the metrics in `results/unsw_evaluation.json` with the Windows reference run.

| Metric | Windows reference run |
| --- | ---: |
| Accuracy | 98.2084% |
| Precision | 92.0239% |
| Recall | 99.6819% |
| F1 score | 95.6999% |
| ROC AUC | 0.995989 |
| True negatives / false positives | 70,118 / 1,548 |
| False negatives / true positives | 57 / 17,860 |

The simulation recorded **70,175 allowed** flows and **19,408 simulated blocks**. These decisions apply only to the offline log. Training time varies by machine, and generated files can differ across platforms. The row-based split includes identical feature vectors across training and test, so the scores describe this specific split.

## Dataset citation

H. Mohammadian, A. H. Lashkari, and A. A. Ghorbani, “Poisoning and Evasion: Deep Learning-Based NIDS under Adversarial Attacks,” in *Proc. 21st Annu. Int. Conf. Privacy, Security and Trust (PST)*, 2024, pp. 1–9. [DOI](https://doi.org/10.1109/PST62714.2024.10788064)
