"""
Visualization utilities for the Fraud Detection System.
Generates and saves all report figures to reports/figures/.
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix

FIG_DIR = os.path.join(os.path.dirname(__file__), '..', 'reports', 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

PALETTE = {
    'primary':   '#1F4E79',
    'fraud':     '#C0392B',
    'legit':     '#27AE60',
    'accent':    '#F39C12',
    'bg':        '#F8F9FA',
}

def _save(name: str):
    path = os.path.join(FIG_DIR, name)
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor=PALETTE['bg'])
    plt.close()
    print(f"  Figure saved → {path}")


# ─── Class Distribution ───────────────────────────────────────────────────────

def plot_class_distribution(y, title='Class Distribution'):
    counts = y.value_counts()
    labels = ['Legitimate', 'Fraud']
    colors = [PALETTE['legit'], PALETTE['fraud']]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), facecolor=PALETTE['bg'])
    fig.suptitle(title, fontsize=14, fontweight='bold', color=PALETTE['primary'])

    axes[0].bar(labels, counts.values, color=colors, edgecolor='white', linewidth=1.5)
    axes[0].set_title('Transaction Counts', color=PALETTE['primary'])
    axes[0].set_ylabel('Count')
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 30, f'{v:,}', ha='center', fontweight='bold')

    axes[1].pie(counts.values, labels=labels, colors=colors,
                autopct='%1.2f%%', startangle=90,
                wedgeprops={'edgecolor': 'white', 'linewidth': 2})
    axes[1].set_title('Class Proportions', color=PALETTE['primary'])

    plt.tight_layout()
    _save('class_distribution.png')


# ─── Confusion Matrix ────────────────────────────────────────────────────────

def plot_confusion_matrix(y_test, y_pred):
    cm = confusion_matrix(y_test, y_pred)
    labels = ['Legitimate', 'Fraud']

    fig, ax = plt.subplots(figsize=(6, 5), facecolor=PALETTE['bg'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels,
                linewidths=0.5, ax=ax, cbar=False,
                annot_kws={'size': 14, 'weight': 'bold'})
    ax.set_title('Confusion Matrix', fontsize=14, fontweight='bold',
                 color=PALETTE['primary'], pad=12)
    ax.set_ylabel('Actual', fontsize=11)
    ax.set_xlabel('Predicted', fontsize=11)

    # colour diagonal
    for i in range(len(labels)):
        ax.add_patch(plt.Rectangle((i, i), 1, 1, fill=True,
                     alpha=0.15, color=PALETTE['legit']))
    plt.tight_layout()
    _save('confusion_matrix.png')


# ─── ROC Curve ───────────────────────────────────────────────────────────────

def plot_roc_curve(y_test, y_pred_prob, auc_score: float):
    fpr, tpr, _ = roc_curve(y_test, y_pred_prob)

    fig, ax = plt.subplots(figsize=(7, 6), facecolor=PALETTE['bg'])
    ax.plot(fpr, tpr, lw=2.5, color=PALETTE['primary'],
            label=f'Random Forest (AUC = {auc_score:.4f})')
    ax.plot([0, 1], [0, 1], '--', lw=1.5, color='grey', label='Random Classifier')
    ax.fill_between(fpr, tpr, alpha=0.08, color=PALETTE['primary'])
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curve — Fraud Detection', fontsize=14,
                 fontweight='bold', color=PALETTE['primary'])
    ax.legend(loc='lower right', fontsize=11)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save('roc_curve.png')


# ─── Precision-Recall Curve ──────────────────────────────────────────────────

def plot_precision_recall_curve(y_test, y_pred_prob, avg_precision: float):
    precision, recall, _ = precision_recall_curve(y_test, y_pred_prob)
    baseline = y_test.mean()

    fig, ax = plt.subplots(figsize=(7, 6), facecolor=PALETTE['bg'])
    ax.plot(recall, precision, lw=2.5, color=PALETTE['fraud'],
            label=f'Random Forest (AP = {avg_precision:.4f})')
    ax.axhline(baseline, linestyle='--', color='grey',
               label=f'Baseline (fraud rate = {baseline:.3f})')
    ax.fill_between(recall, precision, alpha=0.08, color=PALETTE['fraud'])
    ax.set_xlabel('Recall', fontsize=12)
    ax.set_ylabel('Precision', fontsize=12)
    ax.set_title('Precision-Recall Curve', fontsize=14,
                 fontweight='bold', color=PALETTE['primary'])
    ax.legend(loc='upper right', fontsize=11)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save('precision_recall_curve.png')


# ─── Feature Importance ──────────────────────────────────────────────────────

def plot_feature_importance(importance_df, top_n: int = 12):
    df = importance_df.head(top_n).sort_values('importance')

    fig, ax = plt.subplots(figsize=(8, 6), facecolor=PALETTE['bg'])
    bars = ax.barh(df['feature'], df['importance'],
                   color=PALETTE['primary'], edgecolor='white', linewidth=0.8)

    # colour top 3
    for bar in bars[-3:]:
        bar.set_color(PALETTE['fraud'])

    for bar, val in zip(bars, df['importance']):
        ax.text(val + 0.001, bar.get_y() + bar.get_height() / 2,
                f'{val:.4f}', va='center', fontsize=9)

    ax.set_title(f'Top {top_n} Feature Importances', fontsize=14,
                 fontweight='bold', color=PALETTE['primary'])
    ax.set_xlabel('Importance (Mean Decrease in Impurity)', fontsize=11)
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    _save('feature_importance.png')


# ─── Amount Distribution ─────────────────────────────────────────────────────

def plot_amount_distribution(df):
    legit = np.log1p(df[df['class'] == 0]['amount'])
    fraud = np.log1p(df[df['class'] == 1]['amount'])

    fig, ax = plt.subplots(figsize=(9, 5), facecolor=PALETTE['bg'])
    ax.hist(legit, bins=60, alpha=0.6, color=PALETTE['legit'],
            label='Legitimate', density=True)
    ax.hist(fraud, bins=60, alpha=0.6, color=PALETTE['fraud'],
            label='Fraud',       density=True)
    ax.set_xlabel('log(Amount + 1)', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title('Transaction Amount Distribution by Class', fontsize=14,
                 fontweight='bold', color=PALETTE['primary'])
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save('amount_distribution.png')


# ─── Metrics Dashboard ───────────────────────────────────────────────────────

def plot_metrics_dashboard(results: dict):
    metrics = {
        'Precision': results['precision'],
        'Recall':    results['recall'],
        'F1-Score':  results['f1_score'],
        'ROC-AUC':   results['roc_auc'],
        'Avg Prec':  results['average_precision'],
    }

    fig, ax = plt.subplots(figsize=(9, 5), facecolor=PALETTE['bg'])
    colors = [PALETTE['primary']] * 3 + [PALETTE['accent']] * 2
    bars = ax.bar(metrics.keys(), metrics.values(), color=colors,
                  edgecolor='white', linewidth=1.5, width=0.5)

    for bar, val in zip(bars, metrics.values()):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f'{val:.4f}', ha='center', fontsize=11, fontweight='bold')

    ax.set_ylim(0, 1.15)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Performance — Key Metrics', fontsize=14,
                 fontweight='bold', color=PALETTE['primary'])
    ax.axhline(0.9, linestyle='--', color='grey', alpha=0.5, label='0.9 threshold')
    ax.legend(fontsize=10)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    _save('metrics_dashboard.png')


# ─── All-in-one helper ───────────────────────────────────────────────────────

def generate_all_plots(df, y_test, results):
    """Generate every figure needed for the report."""
    print("\n  Generating report figures …")
    plot_class_distribution(df['class'])
    plot_confusion_matrix(y_test, results['y_pred'])
    plot_roc_curve(y_test, results['y_pred_prob'], results['roc_auc'])
    plot_precision_recall_curve(y_test, results['y_pred_prob'],
                                results['average_precision'])
    if 'feature_importance' in results:
        plot_feature_importance(results['feature_importance'])
    plot_amount_distribution(df)
    plot_metrics_dashboard(results)
    print("  All figures saved to reports/figures/")
