

# COMPAS Fairness Audit

## **Project Overview**

This project performs a fairness audit of the COMPAS recidivism dataset using IBM’s AIF360 toolkit. The goal is to identify and mitigate racial bias in AI predictions and generate visualizations and reports that summarize fairness metrics.

### **Key Features**

* Loads the COMPAS dataset locally.
* Trains a baseline Logistic Regression model.
* Applies **Reweighing preprocessing** to reduce bias.
* Computes **accuracy, false positive rate (FPR), and false negative rate (FNR)** for privileged (White) and unprivileged (Black) groups.
* Generates **FPR and FNR bar charts** for visualization.
* Creates a **TXT report** summarizing metrics for manual inclusion in Word assignments.

---

## **Prerequisites**

* Python 3.10+
* Virtual environment recommended

### **Python Dependencies**

```bash
pip install aif360 scikit-learn pandas matplotlib
```

---

## **Setup Instructions**

1. Clone or download the project folder.
2. Activate the virtual environment:

```powershell
.\venv\Scripts\Activate.ps1  # Windows PowerShell
# OR
source venv/bin/activate      # macOS / Linux
```

3. Ensure the COMPAS CSV is placed locally in:

```
venv/Lib/site-packages/aif360/data/raw/compas/compas-scores-two-years.csv
```

---

## **Running the Audit**

Execute the main script:

```bash
python compas_fairness_audit.py
```

This will:

* Train baseline and reweighed models.
* Print metrics in the console.
* Save bar charts: `FPR_chart.png` and `FNR_chart.png`.
* Generate a textual report: `compas_fairness_report.txt`.

---

## **Outputs**

1. **Metrics:** Accuracy, FPR, FNR for privileged/unprivileged groups.
2. **Visualizations:** Bar charts of FPR and FNR for comparison.
3. **Report:** Summary of findings for inclusion in assignment submission.

---

## **Notes**

* TensorFlow and some optional AIF360 modules are not required for this simplified audit.
* The focus is on **fairness evaluation and visualization**, not complex post-processing methods.

---
