"""
Credit Card Fraud Detection System
===================================
A machine learning pipeline for detecting fraudulent financial transactions
using Random Forest classification with comprehensive evaluation metrics.
"""

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import (
    classification_report, confusion_matrix,
    precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, precision_recall_curve,
    average_precision_score
)
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_class_weight
import joblib
import os


# ─────────────────────────────────────────
#  Data Generation (Simulated Dataset)
# ─────────────────────────────────────────

def generate_synthetic_data(n_samples: int = 10000, fraud_ratio: float = 0.02, random_state: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic credit card transaction dataset that mimics
    real-world class imbalance (≈2% fraud rate).

    Parameters
    ----------
    n_samples    : Total number of transactions
    fraud_ratio  : Proportion of fraudulent transactions
    random_state : Seed for reproducibility

    Returns
    -------
    pd.DataFrame with transaction features and binary label
    """
    np.random.seed(random_state)

    n_fraud = int(n_samples * fraud_ratio)
    n_legit = n_samples - n_fraud

    # --- Legitimate transactions ---
    legit = {
        'amount':       np.random.lognormal(mean=3.5, sigma=1.2, size=n_legit),
        'hour':         np.random.randint(6, 23, size=n_legit),
        'v1':           np.random.normal(0.1,  1.0, n_legit),
        'v2':           np.random.normal(0.2,  1.0, n_legit),
        'v3':           np.random.normal(-0.1, 1.0, n_legit),
        'v4':           np.random.normal(0.05, 1.0, n_legit),
        'v5':           np.random.normal(0.0,  1.0, n_legit),
        'v6':           np.random.normal(-0.05,1.0, n_legit),
        'v7':           np.random.normal(0.1,  1.0, n_legit),
        'v8':           np.random.normal(0.0,  1.0, n_legit),
        'transaction_count_1h': np.random.poisson(2, n_legit),
        'merchant_category':    np.random.randint(0, 10, n_legit),
        'is_foreign':           np.random.binomial(1, 0.05, n_legit),
        'class':        np.zeros(n_legit, dtype=int),
    }

    # --- Fraudulent transactions (distinct statistical profile) ---
    fraud = {
        'amount':       np.random.lognormal(mean=5.0, sigma=1.5, size=n_fraud),
        'hour':         np.random.choice([0, 1, 2, 3, 4, 22, 23], size=n_fraud),
        'v1':           np.random.normal(-3.0, 2.0, n_fraud),
        'v2':           np.random.normal(2.5,  2.0, n_fraud),
        'v3':           np.random.normal(-4.0, 2.0, n_fraud),
        'v4':           np.random.normal(3.0,  2.0, n_fraud),
        'v5':           np.random.normal(-1.5, 1.5, n_fraud),
        'v6':           np.random.normal(2.0,  1.5, n_fraud),
        'v7':           np.random.normal(-2.0, 1.5, n_fraud),
        'v8':           np.random.normal(1.5,  1.5, n_fraud),
        'transaction_count_1h': np.random.poisson(8, n_fraud),
        'merchant_category':    np.random.randint(0, 10, n_fraud),
        'is_foreign':           np.random.binomial(1, 0.40, n_fraud),
        'class':        np.ones(n_fraud, dtype=int),
    }

    df = pd.concat([pd.DataFrame(legit), pd.DataFrame(fraud)], ignore_index=True)
    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    df['amount'] = df['amount'].round(2)
    return df


# ─────────────────────────────────────────
#  Feature Engineering
# ─────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add domain-informed features before modelling."""
    df = df.copy()
    df['log_amount']      = np.log1p(df['amount'])
    df['is_night']        = df['hour'].apply(lambda h: 1 if h < 6 or h >= 22 else 0)
    df['high_velocity']   = (df['transaction_count_1h'] > 5).astype(int)
    df['amount_x_foreign']= df['amount'] * df['is_foreign']
    return df


# ─────────────────────────────────────────
#  Data Preprocessing
# ─────────────────────────────────────────

def preprocess(df: pd.DataFrame, target_col: str = 'class'):
    """
    Split into features / target and apply RobustScaler
    (better than StandardScaler for skewed financial data).

    Returns X_train, X_test, y_train, y_test, feature_names
    """
    df = engineer_features(df)
    feature_cols = [c for c in df.columns if c != target_col]

    X = df[feature_cols]
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, feature_cols, scaler


# ─────────────────────────────────────────
#  Model Training
# ─────────────────────────────────────────

def train_model(X_train, y_train) -> RandomForestClassifier:
    """
    Train a Random Forest classifier with class-weight balancing
    to handle the severe class imbalance in fraud datasets.
    """
    classes = np.unique(y_train)
    weights = compute_class_weight('balanced', classes=classes, y=y_train)
    class_weight_dict = dict(zip(classes, weights))

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_split=10,
        min_samples_leaf=4,
        max_features='sqrt',
        class_weight=class_weight_dict,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model


# ─────────────────────────────────────────
#  Evaluation
# ─────────────────────────────────────────

def evaluate_model(model, X_test, y_test, feature_names=None) -> dict:
    """
    Compute Precision, Recall, F1-Score, ROC-AUC, and
    Average Precision for the fraud class.
    """
    y_pred      = model.predict(X_test)
    y_pred_prob = model.predict_proba(X_test)[:, 1]

    precision = precision_score(y_test, y_pred)
    recall    = recall_score(y_test, y_pred)
    f1        = f1_score(y_test, y_pred)
    roc_auc   = roc_auc_score(y_test, y_pred_prob)
    avg_prec  = average_precision_score(y_test, y_pred_prob)
    cm        = confusion_matrix(y_test, y_pred)

    results = {
        'precision':         precision,
        'recall':            recall,
        'f1_score':          f1,
        'roc_auc':           roc_auc,
        'average_precision': avg_prec,
        'confusion_matrix':  cm,
        'y_pred':            y_pred,
        'y_pred_prob':       y_pred_prob,
    }

    if feature_names is not None and hasattr(model, 'feature_importances_'):
        importance_df = pd.DataFrame({
            'feature':   feature_names,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        results['feature_importance'] = importance_df

    return results


def print_report(results: dict, y_test):
    """Pretty-print evaluation results to stdout."""
    sep = "=" * 55
    print(f"\n{sep}")
    print("       FRAUD DETECTION — MODEL EVALUATION REPORT")
    print(sep)
    print(f"  Precision         : {results['precision']:.4f}")
    print(f"  Recall            : {results['recall']:.4f}")
    print(f"  F1-Score          : {results['f1_score']:.4f}")
    print(f"  ROC-AUC           : {results['roc_auc']:.4f}")
    print(f"  Average Precision : {results['average_precision']:.4f}")
    print(f"\n  Confusion Matrix:\n{results['confusion_matrix']}")
    print(f"\n  Detailed Classification Report:")
    print(classification_report(y_test, results['y_pred'],
                                 target_names=['Legitimate', 'Fraud']))

    if 'feature_importance' in results:
        print("\n  Top 10 Important Features:")
        print(results['feature_importance'].head(10).to_string(index=False))
    print(sep)


# ─────────────────────────────────────────
#  Cross-Validation
# ─────────────────────────────────────────

def cross_validate_model(model, X, y, cv: int = 5) -> dict:
    """Run stratified k-fold CV and return mean ± std for key metrics."""
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)

    cv_f1  = cross_val_score(model, X, y, cv=skf, scoring='f1',        n_jobs=-1)
    cv_roc = cross_val_score(model, X, y, cv=skf, scoring='roc_auc',   n_jobs=-1)
    cv_pre = cross_val_score(model, X, y, cv=skf, scoring='precision',  n_jobs=-1)
    cv_rec = cross_val_score(model, X, y, cv=skf, scoring='recall',     n_jobs=-1)

    cv_results = {
        'f1':        (cv_f1.mean(),  cv_f1.std()),
        'roc_auc':   (cv_roc.mean(), cv_roc.std()),
        'precision': (cv_pre.mean(), cv_pre.std()),
        'recall':    (cv_rec.mean(), cv_rec.std()),
    }

    print("\n  Cross-Validation Results (5-Fold):")
    for metric, (mean, std) in cv_results.items():
        print(f"    {metric:<12}: {mean:.4f} ± {std:.4f}")

    return cv_results


# ─────────────────────────────────────────
#  Persistence
# ─────────────────────────────────────────

def save_model(model, scaler, path: str = 'models/'):
    """Persist trained model and scaler to disk."""
    os.makedirs(path, exist_ok=True)
    joblib.dump(model,  os.path.join(path, 'fraud_rf_model.pkl'))
    joblib.dump(scaler, os.path.join(path, 'scaler.pkl'))
    print(f"\n  Model saved → {path}fraud_rf_model.pkl")
    print(f"  Scaler saved → {path}scaler.pkl")


def load_model(path: str = 'models/'):
    """Load persisted model and scaler."""
    model  = joblib.load(os.path.join(path, 'fraud_rf_model.pkl'))
    scaler = joblib.load(os.path.join(path, 'scaler.pkl'))
    return model, scaler


def predict_transaction(transaction: dict, model, scaler, feature_names: list) -> dict:
    """
    Score a single transaction dict.

    Returns a dict with 'prediction' (0/1) and 'fraud_probability'.
    """
    df = pd.DataFrame([transaction])
    df = engineer_features(df)
    df = df[feature_names]
    X  = scaler.transform(df)

    pred  = model.predict(X)[0]
    prob  = model.predict_proba(X)[0][1]

    return {
        'prediction':       int(pred),
        'fraud_probability': round(float(prob), 4),
        'label':            'FRAUD' if pred == 1 else 'LEGITIMATE'
    }


# ─────────────────────────────────────────
#  Main Pipeline
# ─────────────────────────────────────────

def main():
    print("\n🔍 Credit Card Fraud Detection System")
    print("  Generating synthetic transaction data …")
    df = generate_synthetic_data(n_samples=10000, fraud_ratio=0.02)

    fraud_pct = df['class'].mean() * 100
    print(f"  Dataset: {len(df):,} transactions | Fraud rate: {fraud_pct:.2f}%")

    print("\n  Preprocessing & feature engineering …")
    X_train, X_test, y_train, y_test, feature_names, scaler = preprocess(df)

    print("  Training Random Forest classifier …")
    model = train_model(X_train, y_train)

    print("\n  Evaluating on held-out test set …")
    results = evaluate_model(model, X_test, y_test, feature_names)
    print_report(results, y_test)

    print("\n  Running cross-validation …")
    X_full = df[[c for c in df.columns if c != 'class']]
    X_full = engineer_features(X_full)[feature_names]
    cross_validate_model(model, scaler.transform(X_full), df['class'])

    save_model(model, scaler)

    # --- Demo single-transaction scoring ---
    sample_txn = {
        'amount': 4500.0, 'hour': 2,
        'v1': -3.1, 'v2': 2.7, 'v3': -4.2, 'v4': 3.1,
        'v5': -1.6, 'v6': 2.1, 'v7': -2.3, 'v8': 1.8,
        'transaction_count_1h': 9,
        'merchant_category': 5, 'is_foreign': 1
    }
    result = predict_transaction(sample_txn, model, scaler, feature_names)
    print(f"\n  Sample Transaction Score → {result['label']}  "
          f"(fraud probability: {result['fraud_probability']:.2%})")

    print("\n✅ Pipeline complete.\n")


if __name__ == '__main__':
    main()
