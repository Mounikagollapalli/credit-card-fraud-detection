"""
run_pipeline.py
================
End-to-end pipeline runner — trains the model, evaluates it,
and generates all report figures in one command.

Usage:
    python run_pipeline.py
    python run_pipeline.py --samples 50000 --fraud-ratio 0.015
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from fraud_detection import (
    generate_synthetic_data,
    preprocess,
    train_model,
    evaluate_model,
    print_report,
    cross_validate_model,
    save_model,
)
from visualizations import generate_all_plots


def parse_args():
    p = argparse.ArgumentParser(description='Credit Card Fraud Detection Pipeline')
    p.add_argument('--samples',      type=int,   default=10000, help='Number of transactions')
    p.add_argument('--fraud-ratio',  type=float, default=0.02,  help='Fraud rate (0–1)')
    p.add_argument('--skip-cv',      action='store_true',        help='Skip cross-validation')
    p.add_argument('--skip-plots',   action='store_true',        help='Skip figure generation')
    return p.parse_args()


def main():
    args = parse_args()

    print(f"\n{'='*55}")
    print("   Credit Card Fraud Detection — Full Pipeline")
    print(f"{'='*55}")
    print(f"  Samples     : {args.samples:,}")
    print(f"  Fraud ratio : {args.fraud_ratio:.2%}")

    # 1. Data
    print("\n[1/5] Generating data …")
    df = generate_synthetic_data(
        n_samples=args.samples,
        fraud_ratio=args.fraud_ratio,
        random_state=42
    )
    print(f"      {len(df):,} transactions | "
          f"{df['class'].sum():,} fraud ({df['class'].mean():.2%})")

    # 2. Preprocess
    print("\n[2/5] Preprocessing …")
    X_train, X_test, y_train, y_test, feature_names, scaler = preprocess(df)

    # 3. Train
    print("\n[3/5] Training Random Forest …")
    model = train_model(X_train, y_train)
    print(f"      n_estimators = {model.n_estimators}  |  max_depth = {model.max_depth}")

    # 4. Evaluate
    print("\n[4/5] Evaluating …")
    results = evaluate_model(model, X_test, y_test, feature_names)
    print_report(results, y_test)

    if not args.skip_cv:
        import numpy as np
        X_all = df[[c for c in df.columns if c != 'class']]
        from fraud_detection import engineer_features
        X_all = engineer_features(X_all)[feature_names]
        X_all_scaled = scaler.transform(X_all)
        cross_validate_model(model, X_all_scaled, df['class'])

    # 5. Persist & visualise
    print("\n[5/5] Saving model …")
    save_model(model, scaler)

    if not args.skip_plots:
        generate_all_plots(df, y_test, results)

    print(f"\n{'='*55}")
    print("   Pipeline finished successfully! ✅")
    print(f"{'='*55}\n")


if __name__ == '__main__':
    main()
