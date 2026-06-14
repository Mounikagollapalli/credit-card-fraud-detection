"""
Unit tests for the Credit Card Fraud Detection System.
Run with:  pytest tests/ -v
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import pandas as pd
import pytest

from fraud_detection import (
    generate_synthetic_data,
    engineer_features,
    preprocess,
    train_model,
    evaluate_model,
    predict_transaction,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope='module')
def raw_df():
    return generate_synthetic_data(n_samples=2000, fraud_ratio=0.05, random_state=0)


@pytest.fixture(scope='module')
def trained_pipeline(raw_df):
    X_train, X_test, y_train, y_test, feature_names, scaler = preprocess(raw_df)
    model = train_model(X_train, y_train)
    return model, X_test, y_test, feature_names, scaler


# ── Data Generation ───────────────────────────────────────────────────────────

class TestDataGeneration:

    def test_shape(self, raw_df):
        assert len(raw_df) == 2000

    def test_fraud_rate(self, raw_df):
        rate = raw_df['class'].mean()
        assert 0.03 <= rate <= 0.07, f"Unexpected fraud rate: {rate:.3f}"

    def test_no_nulls(self, raw_df):
        assert raw_df.isnull().sum().sum() == 0

    def test_binary_target(self, raw_df):
        assert set(raw_df['class'].unique()).issubset({0, 1})

    def test_amount_positive(self, raw_df):
        assert (raw_df['amount'] > 0).all()


# ── Feature Engineering ───────────────────────────────────────────────────────

class TestFeatureEngineering:

    def test_new_columns_added(self, raw_df):
        df = engineer_features(raw_df)
        for col in ['log_amount', 'is_night', 'high_velocity', 'amount_x_foreign']:
            assert col in df.columns, f"Missing feature: {col}"

    def test_log_amount_non_negative(self, raw_df):
        df = engineer_features(raw_df)
        assert (df['log_amount'] >= 0).all()

    def test_is_night_binary(self, raw_df):
        df = engineer_features(raw_df)
        assert set(df['is_night'].unique()).issubset({0, 1})

    def test_high_velocity_binary(self, raw_df):
        df = engineer_features(raw_df)
        assert set(df['high_velocity'].unique()).issubset({0, 1})

    def test_original_df_unchanged(self, raw_df):
        _ = engineer_features(raw_df)
        assert 'log_amount' not in raw_df.columns


# ── Preprocessing ─────────────────────────────────────────────────────────────

class TestPreprocessing:

    def test_split_sizes(self, raw_df):
        X_tr, X_te, y_tr, y_te, *_ = preprocess(raw_df)
        assert len(X_tr) + len(X_te) == len(raw_df)
        assert abs(len(X_te) / len(raw_df) - 0.2) < 0.01

    def test_no_class_in_features(self, raw_df):
        *_, feature_names, _ = preprocess(raw_df)
        assert 'class' not in feature_names

    def test_scaling_range(self, raw_df):
        X_tr, X_te, *_ = preprocess(raw_df)
        # Most values should be within [-10, 10] after RobustScaler
        assert np.percentile(np.abs(X_tr), 95) < 15


# ── Model Training & Evaluation ───────────────────────────────────────────────

class TestModel:

    def test_model_trains(self, trained_pipeline):
        model, X_test, y_test, feature_names, scaler = trained_pipeline
        assert hasattr(model, 'predict')

    def test_predictions_binary(self, trained_pipeline):
        model, X_test, y_test, feature_names, scaler = trained_pipeline
        preds = model.predict(X_test)
        assert set(preds).issubset({0, 1})

    def test_probabilities_valid(self, trained_pipeline):
        model, X_test, y_test, feature_names, scaler = trained_pipeline
        probs = model.predict_proba(X_test)[:, 1]
        assert (probs >= 0).all() and (probs <= 1).all()

    def test_f1_score_reasonable(self, trained_pipeline):
        model, X_test, y_test, feature_names, scaler = trained_pipeline
        results = evaluate_model(model, X_test, y_test, feature_names)
        assert results['f1_score'] > 0.5, "F1 unexpectedly low"

    def test_roc_auc_reasonable(self, trained_pipeline):
        model, X_test, y_test, feature_names, scaler = trained_pipeline
        results = evaluate_model(model, X_test, y_test, feature_names)
        assert results['roc_auc'] > 0.8, "ROC-AUC unexpectedly low"

    def test_feature_importance_returned(self, trained_pipeline):
        model, X_test, y_test, feature_names, scaler = trained_pipeline
        results = evaluate_model(model, X_test, y_test, feature_names)
        assert 'feature_importance' in results
        assert len(results['feature_importance']) == len(feature_names)

    def test_confusion_matrix_shape(self, trained_pipeline):
        model, X_test, y_test, feature_names, scaler = trained_pipeline
        results = evaluate_model(model, X_test, y_test, feature_names)
        assert results['confusion_matrix'].shape == (2, 2)


# ── Single-Transaction Scoring ────────────────────────────────────────────────

class TestPredictTransaction:

    SAMPLE = {
        'amount': 4500.0, 'hour': 2,
        'v1': -3.1, 'v2': 2.7, 'v3': -4.2, 'v4': 3.1,
        'v5': -1.6, 'v6': 2.1, 'v7': -2.3, 'v8': 1.8,
        'transaction_count_1h': 9,
        'merchant_category': 5, 'is_foreign': 1
    }

    def test_output_keys(self, trained_pipeline):
        model, _, _, feature_names, scaler = trained_pipeline
        out = predict_transaction(self.SAMPLE, model, scaler, feature_names)
        assert {'prediction', 'fraud_probability', 'label'}.issubset(out.keys())

    def test_prediction_binary(self, trained_pipeline):
        model, _, _, feature_names, scaler = trained_pipeline
        out = predict_transaction(self.SAMPLE, model, scaler, feature_names)
        assert out['prediction'] in (0, 1)

    def test_probability_range(self, trained_pipeline):
        model, _, _, feature_names, scaler = trained_pipeline
        out = predict_transaction(self.SAMPLE, model, scaler, feature_names)
        assert 0.0 <= out['fraud_probability'] <= 1.0

    def test_label_consistency(self, trained_pipeline):
        model, _, _, feature_names, scaler = trained_pipeline
        out = predict_transaction(self.SAMPLE, model, scaler, feature_names)
        expected_label = 'FRAUD' if out['prediction'] == 1 else 'LEGITIMATE'
        assert out['label'] == expected_label
