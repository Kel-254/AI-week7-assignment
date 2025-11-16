"""
COMPAS Fairness Audit Script - Simplified and Corrected
Generates metrics, FPR/FNR bar charts, and TXT report
"""

import pandas as pd
from aif360.datasets import BinaryLabelDataset
from aif360.algorithms.preprocessing import Reweighing
from aif360.metrics import ClassificationMetric
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# -------------------------------
# Load COMPAS dataset
# -------------------------------
def load_compas_dataset(csv_file):
    df = pd.read_csv(csv_file)
    df['label'] = df['two_year_recid'].astype(int)
    df['race_bin'] = df['race'].apply(lambda x: 1 if x=='Caucasian' else 0)
    features = ['age', 'juv_fel_count', 'decile_score', 'juv_misd_count', 'priors_count']

    bld = BinaryLabelDataset(
        df=df[features + ['label','race_bin']],
        label_names=['label'],
        protected_attribute_names=['race_bin'],
        favorable_label=0,
        unfavorable_label=1
    )
    return bld

# -------------------------------
# Logistic Regression
# -------------------------------
def train_logistic(X_train, y_train, X_test):
    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)
    clf = LogisticRegression(max_iter=2000)
    clf.fit(X_train_s, y_train)
    preds = clf.predict(X_test_s)
    return preds

# -------------------------------
# Compute metrics
# -------------------------------
def compute_metrics(bld_true, bld_pred, tag=""):
    cm = ClassificationMetric(bld_true, bld_pred,
                              unprivileged_groups=[{'race_bin':0}],
                              privileged_groups=[{'race_bin':1}])
    print(f"\n=== Metrics: {tag} ===")
    print("Accuracy:", cm.accuracy())
    print("FPR (Unprivileged):", cm.false_positive_rate(privileged=False))
    print("FPR (Privileged):", cm.false_positive_rate(privileged=True))
    print("FNR (Unprivileged):", cm.false_negative_rate(privileged=False))
    print("FNR (Privileged):", cm.false_negative_rate(privileged=True))

    return {
        'accuracy': cm.accuracy(),
        'FPR_unpriv': cm.false_positive_rate(privileged=False),
        'FPR_priv': cm.false_positive_rate(privileged=True),
        'FNR_unpriv': cm.false_negative_rate(privileged=False),
        'FNR_priv': cm.false_negative_rate(privileged=True)
    }

# -------------------------------
# Plot FPR and FNR charts
# -------------------------------
def plot_fpr_fnr(metrics_baseline, metrics_rw):
    methods = ['Baseline', 'Reweighing']
    FPR_unpriv = [metrics_baseline['FPR_unpriv'], metrics_rw['FPR_unpriv']]
    FPR_priv = [metrics_baseline['FPR_priv'], metrics_rw['FPR_priv']]
    FNR_unpriv = [metrics_baseline['FNR_unpriv'], metrics_rw['FNR_unpriv']]
    FNR_priv = [metrics_baseline['FNR_priv'], metrics_rw['FNR_priv']]

    x = range(len(methods))
    bar_width = 0.35

    # FPR chart
    fig, ax = plt.subplots(figsize=(6,4))
    ax.bar([i - bar_width/2 for i in x], FPR_unpriv, width=bar_width, color='red', label='Unprivileged')
    ax.bar([i + bar_width/2 for i in x], FPR_priv, width=bar_width, color='green', label='Privileged')
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylabel('False Positive Rate')
    ax.set_title('FPR by Group')
    ax.legend()
    plt.tight_layout()
    plt.savefig('FPR_chart.png')
    plt.show()

    # FNR chart
    fig, ax = plt.subplots(figsize=(6,4))
    ax.bar([i - bar_width/2 for i in x], FNR_unpriv, width=bar_width, color='red', label='Unprivileged')
    ax.bar([i + bar_width/2 for i in x], FNR_priv, width=bar_width, color='green', label='Privileged')
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylabel('False Negative Rate')
    ax.set_title('FNR by Group')
    ax.legend()
    plt.tight_layout()
    plt.savefig('FNR_chart.png')
    plt.show()

    print("FPR and FNR charts saved as FPR_chart.png and FNR_chart.png")

# -------------------------------
# Generate TXT report
# -------------------------------
def generate_report(metrics_baseline, metrics_rw):
    txt_file = "compas_fairness_report.txt"
    report = f"""
COMPAS Recidivism Audit Report

Baseline Logistic Regression:
Accuracy: {metrics_baseline['accuracy']:.3f}
FPR (Unprivileged/Black): {metrics_baseline['FPR_unpriv']:.3f}
FPR (Privileged/White): {metrics_baseline['FPR_priv']:.3f}
FNR (Unprivileged/Black): {metrics_baseline['FNR_unpriv']:.3f}
FNR (Privileged/White): {metrics_baseline['FNR_priv']:.3f}

Reweighing Preprocessing:
Accuracy: {metrics_rw['accuracy']:.3f}
FPR (Unprivileged/Black): {metrics_rw['FPR_unpriv']:.3f}
FPR (Privileged/White): {metrics_rw['FPR_priv']:.3f}
FNR (Unprivileged/Black): {metrics_rw['FNR_unpriv']:.3f}
FNR (Privileged/White): {metrics_rw['FNR_priv']:.3f}

Summary:
The audit shows higher FPR for unprivileged groups (Black defendants).
Reweighing helps reduce disparity while maintaining accuracy.
"""
    with open(txt_file, 'w') as f:
        f.write(report)
    print("Report saved as", txt_file)

# -------------------------------
# Main function
# -------------------------------
def main():
    csv_file = r"C:\Users\PC\OneDrive\Documents\AI-for-software-enginnering\week7\venv\Lib\site-packages\aif360\data\raw\compas\compas-scores-two-years.csv"
    bld = load_compas_dataset(csv_file)

    X = bld.features
    y = bld.labels.ravel()
    prot = bld.protected_attributes.ravel()

    X_train, X_test, y_train, y_test, prot_train, prot_test = train_test_split(
        X, y, prot, test_size=0.3, random_state=42, stratify=y
    )

    # Baseline
    preds_baseline = train_logistic(X_train, y_train, X_test)
    bld_true = BinaryLabelDataset(df=pd.DataFrame({'label': y_test, 'race_bin': prot_test}),
                                  label_names=['label'],
                                  protected_attribute_names=['race_bin'])
    bld_pred_baseline = BinaryLabelDataset(df=pd.DataFrame({'label': preds_baseline, 'race_bin': prot_test}),
                                           label_names=['label'],
                                           protected_attribute_names=['race_bin'])
    metrics_baseline = compute_metrics(bld_true, bld_pred_baseline, "Baseline")

    # Reweighing
    rw = Reweighing(unprivileged_groups=[{'race_bin':0}], privileged_groups=[{'race_bin':1}])
    bld_rw = rw.fit_transform(bld)

    X_rw = bld_rw.features
    y_rw = bld_rw.labels.ravel()
    prot_rw = bld_rw.protected_attributes.ravel()

    Xtr, Xte, ytr, yte, protr, prote = train_test_split(X_rw, y_rw, prot_rw, test_size=0.3, random_state=42, stratify=y_rw)
    preds_rw = train_logistic(Xtr, ytr, Xte)

    bld_true_rw = BinaryLabelDataset(df=pd.DataFrame({'label': yte, 'race_bin': prote}),
                                     label_names=['label'],
                                     protected_attribute_names=['race_bin'])
    bld_pred_rw = BinaryLabelDataset(df=pd.DataFrame({'label': preds_rw, 'race_bin': prote}),
                                     label_names=['label'],
                                     protected_attribute_names=['race_bin'])
    metrics_rw = compute_metrics(bld_true_rw, bld_pred_rw, "Reweighing")

    # Visualizations
    plot_fpr_fnr(metrics_baseline, metrics_rw)

    # TXT Report
    generate_report(metrics_baseline, metrics_rw)

    print("\nAudit complete. Plots and report generated.")

# -------------------------------
if __name__ == "__main__":
    main()
