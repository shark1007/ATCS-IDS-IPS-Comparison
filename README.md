# AI-Driven IDS/IPS Comparison Dashboard

A Streamlit-based web dashboard for visualising and comparing the Random Forest model evaluation and offline IDS/IPS simulation results of CIC-IDS2017 and CIC-UNSW-NB15.

## Features

- View overall model performance.
- Compare accuracy, precision, recall, F1-score, ROC-AUC, FPR, FNR and specificity.
- View individual dataset evaluation results and confusion matrices.
- Visualise IDS/IPS simulation results.
- Export combined JSON reports and CSV files.

## Project Structure

```text
ATCS-IDS-IPS-Comparison/
├── app.py
├── requirements.txt
└── README.md
```

The dashboard requires the original `ATCS-CIC-IDS2017` and `ATCS-CIC-UNSW-NB15` project folders, including their generated `results/` files.

All three project folders must be placed in the same parent directory.

## Requirements

- Python 3.10 or later
- pip

## Installation and Usage

### 1. Clone or download the project

Download the GUI project and both original dataset projects into the same parent directory.

### 2. Open a terminal in the GUI project folder

```bash
cd ATCS-IDS-IPS-Comparison
```

### 3. Create and activate a virtual environment (recommended)

**Windows:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the dashboard

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal, usually:

```text
http://localhost:8501
```

## Notes

- The dashboard reads existing JSON, CSV and image files from the original projects.
- No model training or dataset preprocessing is required to run the dashboard.
- Ensure both original project folders and their generated result files are available.
- IDS/IPS actions are simulated only. No live network traffic is monitored or blocked.
