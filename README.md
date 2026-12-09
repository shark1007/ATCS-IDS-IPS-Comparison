# AI-Driven IDS/IPS Comparison Dashboard

A Streamlit dashboard for comparing Random Forest-based Intrusion Detection and Prevention System (IDS/IPS) performance using the CIC-IDS2017 and CIC-UNSW-NB15 datasets.

## Projects

This repository contains three main components:

ATCS-CIC-IDS2017 – Network traffic classification using the CIC-IDS2017 dataset.

ATCS-CIC-UNSW-NB15 – Network traffic classification using the CIC-UNSW-NB15 dataset.

Comparison Dashboard – A Streamlit application for comparing model performance and viewing IDS/IPS simulation results.

## Features

- Model performance comparison

- Accuracy, precision, recall, F1-score and ROC-AUC

- Confusion matrix and ROC curve visualisations

- IDS/IPS traffic simulation results

- Dataset-specific performance summaries

- Exportable reports and CSV results

## Project Structure

ATCS-IDS-IPS-Comparison/
├── ATCS-CIC-IDS2017/
│   ├── dataset/
│   ├── scripts/
│   ├── results/
│   └── README.md
│
├── ATCS-CIC-UNSW-NB15/
│   ├── dataset/
│   ├── scripts/
│   ├── results/
│   └── README.md
│
├── app.py
├── requirements.txt
└── README.md

## Requirements

- Python 3.10 or later
- pip

## Installation and Usage

### 1. Clone or download the project

git clone https://github.com/shark1007/ATCS-IDS-IPS-Comparison.git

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


## IDS/IPS Processing Pipelines

**CIC-IDS2017**

| Stage | Description |
| ----- | ------------------------------ |
| 3.1   | Dataset Loading and Inspection |
| 3.2   | Dataset Combination |
| 3.3   | Data Cleaning |
| 3.4   | Feature Preparation |
| 3.5   | Random Forest Model Training |
| 3.6   | Model Evaluation |
| 3.7   | IDS/IPS Simulation |

**CIC-UNSW-NB15**

| Stage | Description |
| ----- | ----------------------------- |
| 4.1   | Dataset Inspection |
| 4.2   | Data Integration and Cleaning |
| 4.3   | Feature Preparation |
| 4.4   | Model Training |
| 4.5   | Model Evaluation |
| 4.6   | IDS Simulation |

## Notes

- The dashboard reads existing model evaluation, training and simulation results. It does not retrain the models.
- Both dataset project folders and their required `results/` files must be present to use the complete dashboard.
- Raw and processed datasets are excluded from this repository because of their large file sizes.
- To rerun the full training pipelines, obtain the original datasets separately.
- IDS/IPS actions are simulated using offline testing data. No live network traffic or actual firewall rules are modified.
