# ATCS CIC-IDS2017

This coursework project trains and evaluates a Random Forest to classify CIC-IDS2017 network flows as benign or malicious. Follow stages 3.1–3.6 to reproduce the baseline.

## 1. Clone and install

Install **64-bit CPython 3.11.5** to match the Windows reference run. The commands below use the Python 3.11 installation on your machine to create the virtual environment. Allow at least **8 GB of free disk space** for the CSVs, environment, and generated files.

Clone the repository and enter its folder.

```sh
git clone https://github.com/Lam44100/ATCS-CIC-IDS2017.git
cd ATCS-CIC-IDS2017
```

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Once the prompt shows `(.venv)`, install and check the dependencies.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -c constraints.txt
.\.venv\Scripts\python.exe -m pip check
```

**macOS or Linux (Bash or Zsh)**

```sh
python3.11 -m venv .venv
source .venv/bin/activate
```

Once the prompt shows `(.venv)`, install and check the dependencies.

```sh
./.venv/bin/python -m pip install -r requirements.txt -c constraints.txt
./.venv/bin/python -m pip check
```

The install commands point directly to the Python executable inside `.venv`, so packages go into the project environment. Use the same terminal for the steps below. If you open a new terminal, return to the repository folder and run the activation command again.

## 2. Get the dataset

The eight raw CSVs are about **885 MB** in total. GitHub handles the code and documentation, and the CSVs are downloaded separately.

- **Download and verify in one command.** The script downloads missing CSVs from a pinned mirror revision and checks all eight against the reference SHA-256 values. [Hugging Face mirror](https://huggingface.co/datasets/c01dsnap/CIC-IDS2017/tree/4e9edfa727f800b6f595bc2ee7420527156562b2)
- **Download manually from the publisher.** Open the CIC dataset page, click **Download this dataset**, and select **MachineLearningCSV.zip**. Extract the eight original `*.pcap_ISCX.csv` files directly into `dataset/raw/`. Keep the original filenames and bytes. The expected names and checksums are listed in [raw_manifest.json](dataset/raw_manifest.json). [Official UNB dataset](https://www.unb.ca/cic/datasets/ids-2017.html)

For the automatic download:

```powershell
python ./dataset/prepare.py --download
```

For files you copied or extracted yourself:

```powershell
python ./dataset/prepare.py
```

Continue when you see `All 8 CSVs match the reference dataset.` If a checksum fails, move the mismatched file out of `dataset/raw/` and rerun the download. The verifier leaves existing files in place.

## 3. Run the six stages

Run from the repository root. Keep a single pair of quotes around filenames with spaces. If a step reports an error, fix it before starting the next step.

```powershell
python './scripts/3.1 load.py'
python './scripts/3.2 Combine.py'
python './scripts/3.3 Data Cleaning.py'
python './scripts/3.4 Feature Preparation.py'
python './scripts/3.5 Random Forest Model Training.py'
python './scripts/3.6 Model Evaluation.py'
python './scripts/3.7 IDS-IPS Simulation.py'
```

| Stage | What to expect |
| --- | --- |
| 3.1 Load | Discovers eight CSVs and previews their data. |
| 3.2 Combine | Combines 2,830,743 rows into `dataset/processed/cicids2017_combined.pkl`. |
| 3.3 Clean | Produces 2,522,362 cleaned rows in `dataset/processed/cicids2017_cleaned.pkl`. |
| 3.4 Prepare features | Saves 1,998,484 training rows and 499,621 test rows with 77 features. Saves split arrays and a manifest in `dataset/processed/`. |
| 3.5 Train | Saves a 50-tree Random Forest in `models/` and a training summary in `results/`. |
| 3.6 Evaluate | Saves `random_forest_evaluation.json`, `confusion_matrix.png`, `roc_curve.png`, and prediction arrays in `results/`. |
| 3.7 IDS/IPS Simulation | Uses the trained model to classify the testing data and assign simulated `ALLOW` or `SIMULATED_BLOCK` actions. Saves `ids_ips_simulation.json` and `ids_ips_simulation.csv` in `results/`. |


## 4. Compare your results

The pipeline uses a fixed random seed and removes exact feature overlap between training and test data. Compare your results with the [reference evaluation](reference/random_forest_evaluation.json).

| Metric | Windows reference run |
| --- | ---: |
| Accuracy | 99.9117% |
| Precision | 99.6677% |
| Recall | 99.8142% |
| F1 score | 99.7409% |
| ROC AUC | 0.999965 |
| True negatives / false positives | 414,309 / 283 |
| False negatives / true positives | 158 / 84,871 |

Training time varies by machine. Compare row counts, feature count, confusion-matrix counts, and rounded metrics. Generated binary files and plots can differ across platforms. These metrics describe the held-out split within CIC-IDS2017.

## Dataset citation

I. Sharafaldin, A. H. Lashkari, and A. A. Ghorbani, “Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization,” in *Proc. 4th Int. Conf. Information Systems Security and Privacy (ICISSP)*, 2018, pp. 108–116. [DOI](https://doi.org/10.5220/0006639801080116)
