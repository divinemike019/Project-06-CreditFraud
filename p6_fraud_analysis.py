# ============================================================
#  PROJECT 6 — CREDIT CARD FRAUD INVESTIGATION
#  Dataset  : ULB Credit Card Fraud Detection (Kaggle)
#  Tool     : Python 3.x | Pandas, Matplotlib, Seaborn, Scikit-learn
#  Author   : Charlie | TheBuild Data Analysis Programme
#  Date     : June 2026
# ============================================================
#  Setup: pip install pandas matplotlib seaborn scikit-learn imbalanced-learn
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import os

sns.set_theme(style="whitegrid")
plt.rcParams.update({"font.family": "Arial", "figure.dpi": 150})

OUTPUT_DIR = "outputs/charts"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── 1. LOAD & INSPECT ────────────────────────────────────────────────────────
df = pd.read_csv("data/creditcard.csv")
print(f"Shape         : {df.shape}")
print(f"Missing values: {df.isnull().sum().sum()}")
print(f"Fraud rate    : {df['Class'].mean()*100:.4f}%")

# ── 2. FEATURE ENGINEERING ───────────────────────────────────────────────────
df["hour_of_day"] = (df["Time"] % 86400 / 3600).astype(int)
df["log_amount"]  = np.log1p(df["Amount"])
df["amount_bucket"] = pd.cut(
    df["Amount"],
    bins=[0, 10, 50, 200, 1000, df["Amount"].max()],
    labels=["< $10","$10–$49","$50–$199","$200–$999","$1,000+"]
)

fraud = df[df["Class"] == 1]
legit = df[df["Class"] == 0]

# ── 3. CLASS DISTRIBUTION BAR ────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 5))
counts = df["Class"].value_counts()
bars = ax.bar(["Legitimate","Fraudulent"], counts.values,
              color=["#0D7377","#C0392B"], edgecolor="white", width=0.5)
ax.bar_label(bars, labels=[f"{v:,}" for v in counts.values], padding=4, fontsize=11)
ax.set_title("Class Distribution — Legitimate vs Fraudulent", fontweight="bold", fontsize=13)
ax.set_ylabel("Transaction Count")
ax.set_yscale("log")
ax.text(1, counts[1]*1.6, f"Fraud rate\n{counts[1]/len(df)*100:.4f}%",
        ha="center", fontsize=10, color="#C0392B", fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/06_class_distribution.png"); plt.close()

# ── 4. HOURLY FRAUD RATE ──────────────────────────────────────────────────────
hourly = df.groupby("hour_of_day").agg(
    total=("Class","count"), fraud=("Class","sum")).reset_index()
hourly["fraud_rate"] = hourly["fraud"] / hourly["total"] * 100

fig, ax = plt.subplots(figsize=(12, 5))
bar_colors = ["#C0392B" if r > 1.0 else "#E8A020" if r > 0.5 else "#0D7377"
              for r in hourly["fraud_rate"]]
ax.bar(hourly["hour_of_day"], hourly["fraud_rate"], color=bar_colors, edgecolor="white")
ax.axhline(hourly["fraud_rate"].mean(), color="#1B3A6B", linestyle="--",
           linewidth=1.5, label=f"Mean rate {hourly['fraud_rate'].mean():.3f}%")
ax.set_title("Fraud Rate by Hour of Day (24-Hour Clock)", fontweight="bold", fontsize=13)
ax.set_xlabel("Hour of Day"); ax.set_ylabel("Fraud Rate (%)")
ax.set_xticks(range(0, 24))
ax.legend()
p1 = mpatches.Patch(color="#C0392B", label="High Risk  (> 1.0%)")
p2 = mpatches.Patch(color="#E8A020", label="Medium Risk (0.5–1.0%)")
p3 = mpatches.Patch(color="#0D7377", label="Low Risk   (< 0.5%)")
ax.legend(handles=[p1, p2, p3], loc="upper right")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/07_hourly_fraud_rate.png"); plt.close()

# ── 5. AMOUNT DISTRIBUTION BY CLASS ──────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, subset, title, color in zip(
    axes,
    [legit["log_amount"], fraud["log_amount"]],
    ["Legitimate Transactions", "Fraudulent Transactions"],
    ["#0D7377", "#C0392B"]
):
    ax.hist(subset, bins=50, color=color, alpha=0.85, edgecolor="white")
    ax.set_title(f"Amount Distribution — {title}", fontweight="bold")
    ax.set_xlabel("log(Amount + 1)")
    ax.set_ylabel("Count")
    ax.axvline(subset.mean(), color="#1B3A6B", linestyle="--",
               linewidth=1.5, label=f"Mean: {np.expm1(subset.mean()):.2f}")
    ax.legend()
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/08_amount_distribution.png"); plt.close()

# ── 6. FRAUD RATE BY AMOUNT BUCKET ───────────────────────────────────────────
bucket_stats = (df.groupby("amount_bucket", observed=True)
                .agg(total=("Class","count"), fraud=("Class","sum"))
                .assign(rate=lambda x: x["fraud"]/x["total"]*100)
                .reset_index())

fig, ax = plt.subplots(figsize=(9, 5))
colors_b = ["#C0392B" if r > 0.3 else "#E8A020" if r > 0.15 else "#0D7377"
            for r in bucket_stats["rate"]]
bars = ax.bar(bucket_stats["amount_bucket"].astype(str), bucket_stats["rate"],
              color=colors_b, edgecolor="white")
ax.bar_label(bars, fmt="%.3f%%", padding=3, fontsize=10)
ax.set_title("Fraud Rate by Transaction Amount Category", fontweight="bold", fontsize=13)
ax.set_xlabel("Amount Category"); ax.set_ylabel("Fraud Rate (%)")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/09_fraud_by_amount.png"); plt.close()

# ── 7. TOP PCA FEATURE CORRELATIONS WITH FRAUD ────────────────────────────────
pca_cols = [f"V{i}" for i in range(1, 29)]
correlations = df[pca_cols + ["Class"]].corr()["Class"].drop("Class").abs().sort_values(ascending=False)
top10 = correlations.head(10)

fig, ax = plt.subplots(figsize=(9, 5))
ax.barh(top10.index[::-1], top10.values[::-1],
        color="#1B3A6B", edgecolor="white")
ax.set_title("Top 10 PCA Features Correlated with Fraud", fontweight="bold", fontsize=13)
ax.set_xlabel("|Correlation with Class|")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/10_feature_correlations.png"); plt.close()

# ── 8. SUMMARY ───────────────────────────────────────────────────────────────
print("\n─── PROJECT 6 SUMMARY ───────────────────────────────")
print(f"Total transactions : {len(df):,}")
print(f"Fraudulent         : {df['Class'].sum():,}  ({df['Class'].mean()*100:.4f}%)")
print(f"Avg legit amount   : ${legit['Amount'].mean():.2f}")
print(f"Avg fraud amount   : ${fraud['Amount'].mean():.2f}")
print(f"Highest-risk hour  : {hourly.loc[hourly['fraud_rate'].idxmax(),'hour_of_day']:02d}:00")
print(f"Top PCA predictor  : {top10.index[0]}")
print("─────────────────────────────────────────────────────")
