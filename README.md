# Project 06 CreditFraud

**Dataset:** ULB Credit Card Fraud Detection (284,807 transactions)  
**Source:** https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud  
**Author:** Charlie | TheBuild Data Analysis Programme | June 2026  
**Tools:** MySQL Workbench · Python 3 · Microsoft Excel

---

## Key Finding

Micro-transactions (<$10) carry 4x higher fraud rate (0.396%). Peak fraud hours: midnight to 3AM. PCA feature V14 is the strongest predictor.

---

## Files

| File | Purpose |
|------|---------|
| `sql/p6_fraud_analysis.sql` | MySQL schema + all analysis queries |
| `python/p6_fraud_analysis.py` | Data cleaning, feature engineering, charts |
| `excel/P6_CreditFraud_Dashboard.xlsx` | Interactive Excel dashboard with charts |

## Folder Structure

```
Project_06_CreditFraud/
├── sql/
│   └── p6_fraud_analysis.sql
├── python/
│   └── p6_fraud_analysis.py
├── excel/
│   └── P6_CreditFraud_Dashboard.xlsx
├── data/          ← place your CSV files here (not committed)
└── outputs/
    └── charts/    ← Python charts saved here
```

## How to Run

```bash
# 1. Download dataset from URL above and place CSVs in data/
# 2. In MySQL Workbench: open and run the SQL file
# 3. Install Python dependencies
pip install pandas numpy matplotlib seaborn scikit-learn openpyxl
# 4. Run the Python script
python python/p6_fraud_analysis.py
# 5. Open the Excel file for the interactive dashboard
```

---
*TheBuild Data Analysis Programme · June 2026*
