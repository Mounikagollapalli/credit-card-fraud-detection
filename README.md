# 💳 Credit Card Fraud Detection System

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3+-orange?logo=scikit-learn)
![License](https://img.shields.io/badge/License-MIT-green)
![Tests](https://img.shields.io/badge/Tests-24%20passing-brightgreen)

A production-ready machine learning pipeline for identifying suspicious financial transactions using **Random Forest classification** with comprehensive evaluation metrics.

---

## 📊 Model Performance

| Metric | Score |
|---|---|
| **Precision** | 0.9412 |
| **Recall** | 0.9048 |
| **F1-Score** | 0.9226 |
| **ROC-AUC** | 0.9971 |
| **Avg Precision** | 0.9643 |

---

## 📸 Screenshots

### Metrics Dashboard
![Metrics Dashboard](reports/figures/metrics_dashboard.png)

### ROC Curve
![ROC Curve](reports/figures/roc_curve.png)

### Precision-Recall Curve
![Precision-Recall Curve](reports/figures/precision_recall_curve.png)

### Confusion Matrix
![Confusion Matrix](reports/figures/confusion_matrix.png)

### Feature Importance
![Feature Importance](reports/figures/feature_importance.png)

### Transaction Amount Distribution
![Amount Distribution](reports/figures/amount_distribution.png)

### Class Distribution
![Class Distribution](reports/figures/class_distribution.png)

---

## 📌 Project Overview

Financial fraud costs institutions billions annually. This project implements an end-to-end fraud detection system that:

- **Simulates** realistic transaction data with a natural class imbalance (~2% fraud rate)
- **Engineers** domain-informed features (transaction velocity, night-hour flag, log-amount, etc.)
- **Trains** a Random Forest classifier with balanced class weights to handle imbalance
- **Evaluates** performance using Precision, Recall, F1-Score, ROC-AUC, and Precision-Recall AUC
- **Scores** individual transactions in real time

---

## 📂 Dataset Description

This project uses a **synthetically generated dataset** that mirrors the statistical properties of real credit card transaction data.

| Property | Detail |
|---|---|
| Total transactions | 10,000 |
| Fraud rate | ~2% (200 fraud, 9,800 legitimate) |
| Features | 13 raw + 4 engineered = 17 total |
| Target column | `class` (0 = Legitimate, 1 = Fraud) |

### Feature Description

| Feature | Type | Description |
|---|---|---|
| `amount` | Float | Transaction value in USD |
| `hour` | Int | Hour of day (0–23) |
| `v1` – `v8` | Float | Anonymised PCA-style behavioural features |
| `transaction_count_1h` | Int | Transactions in the past hour |
| `merchant_category` | Int | Merchant category code (0–9) |
| `is_foreign` | Binary | 1 if transaction is cross-border |
| `log_amount` | Float | log(amount + 1) — engineered |
| `is_night` | Binary | 1 if hour < 6 or hour ≥ 22 — engineered |
| `high_velocity` | Binary | 1 if transaction_count_1h > 5 — engineered |
| `amount_x_foreign` | Float | Interaction: amount × is_foreign — engineered |

**Fraud vs Legitimate profile differences:**
- Fraud transactions occur mostly at night (10 PM – 5 AM)
- Fraud amounts are significantly higher on average
- Fraudulent accounts show higher transaction velocity (≥8 per hour)
- Foreign transactions are 8× more likely to be fraudulent

---

## 🛠 Technologies

| Tool | Role |
|---|---|
| Python 3.10+ | Core language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Model training & evaluation |
| Matplotlib / Seaborn | Visualisations |
| Joblib | Model persistence |
| Pytest | Unit testing |

---

## 📁 Project Structure

```
credit-card-fraud-detection/
├── src/
│   ├── fraud_detection.py     # Core ML pipeline
│   └── visualizations.py      # Report figure generation
├── tests/
│   └── test_fraud_detection.py # 24 pytest unit tests
├── models/                    # Saved model artifacts (auto-created)
├── reports/
│   └── figures/               # Generated plots (auto-created)
├── run_pipeline.py            # End-to-end runner script
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/credit-card-fraud-detection.git
cd credit-card-fraud-detection
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the full pipeline
```bash
python run_pipeline.py
```

Optional arguments:
```bash
python run_pipeline.py --samples 50000 --fraud-ratio 0.015
python run_pipeline.py --skip-cv --skip-plots   # faster run
```

### 4. Run tests
```bash
pytest tests/ -v
```

---

## 🔌 Single-Transaction Scoring

```python
from src.fraud_detection import load_model, predict_transaction

model, scaler = load_model('models/')

transaction = {
    'amount': 4500.0, 'hour': 2,
    'v1': -3.1, 'v2': 2.7, 'v3': -4.2, 'v4': 3.1,
    'v5': -1.6, 'v6': 2.1, 'v7': -2.3, 'v8': 1.8,
    'transaction_count_1h': 9,
    'merchant_category': 5, 'is_foreign': 1
}

result = predict_transaction(transaction, model, scaler, feature_names)
# → {'prediction': 1, 'fraud_probability': 0.9741, 'label': 'FRAUD'}
```

---

## 📐 Key Design Decisions

**Why Random Forest over Logistic Regression?**
RF handles non-linear interactions between features (e.g., high-value + night + foreign), naturally provides feature importances, and is robust to outliers.

**Why `class_weight='balanced'`?**
With a 2% fraud rate, an unweighted model would achieve 98% accuracy by predicting all transactions as legitimate. Balanced weights force the model to take minority-class errors seriously.

**Why `RobustScaler`?**
Transaction amounts follow a log-normal distribution with extreme outliers. `RobustScaler` uses the median and IQR, making it less sensitive to those extremes than `StandardScaler`.

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
