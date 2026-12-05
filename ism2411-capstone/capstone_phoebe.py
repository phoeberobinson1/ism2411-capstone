"""
ISM2411 Capstone — Small-Business Loan Portfolio Analysis
Author: Phoebe Robinson
Date: December 6, 2026

Module 13 Data Quality Observations (from raw inspection):
  - Raw dataset has 5,000 rows and 11 columns, including 40 exact duplicate rows.
  - Column names contain spaces and capital letters.
  - application_date has 30 missing rows and is stored as text (may include invalid entries like TBD).
  - loan_amount and profit are stored as text with "$" and "," characters; profit has negative
    values representing real bank losses on defaulted loans (keep these rows).
  - industry has formatting inconsistencies plus two misspellings: "Resturants" and "Constrction".
  - region is missing in 128 rows; credit_score is missing in 91 rows.
  - employees has an impossible max value of 9999 (75th percentile is 23), indicating a placeholder.

Business Questions:
1. How does the default rate change as credit scores fall?
2. Which industries make the bank money, and which lose it?
3. Do riskier borrowers pay enough extra interest to cover the losses?

AI Disclosure: Used Google Gemini to look up pandas and matplotlib syntax (such as subplot formatting, rotating tick labels, and formatting chart axes) and verify code structure; selected business questions, ran the analysis, interpreted all charts, and wrote all report text myself.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ── 1. LOAD ───────────────────────────────────────────────────
DATA_FILE = "data/capstone_finance.csv"
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())

# ── 2. CLEAN ──────────────────────────────────────────────────
# Document every decision with a comment explaining WHY.

# Standardize column names
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Drop rows missing essential identifiers
# Reason: cannot analyze loan timing without an application date
df = df.dropna(subset=["application_date"])

# Parse application_date — coerce bad dates to NaT, then drop unparseable rows
df["application_date"] = pd.to_datetime(df["application_date"], format="mixed", errors="coerce")
df = df.dropna(subset=["application_date"])

# Fix loan_amount and profit: strip "$" and ",", convert to float
df["loan_amount"] = df["loan_amount"].str.replace("$", "", regex=False)
df["loan_amount"] = df["loan_amount"].str.replace(",", "", regex=False).astype(float)

df["profit"] = df["profit"].str.replace("$", "", regex=False)
df["profit"] = df["profit"].str.replace(",", "", regex=False).astype(float)

# Remove impossible values that describe() reveals
# Reason: 9999 employees is a placeholder someone typed, not a real small-business headcount
df = df[df["employees"] != 9999]

# Fill missing credit_score with median (low %, aggregate impact minimal)
df["credit_score"] = df["credit_score"].fillna(df["credit_score"].median())

# Fill missing region with "Unknown" so valid loan records are preserved
df["region"] = df["region"].fillna("Unknown")

# Fix category typos: case and spaces first, then the misspellings that value_counts() shows
df["industry"] = df["industry"].str.strip().str.title()
df["industry"] = df["industry"].replace(
    {"Resturants": "Restaurants", "Constrction": "Construction"}
)

# Remove duplicates
df = df.drop_duplicates()
print("Clean shape:", df.shape)

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
df["is_default"] = (df["loan_status"] == "Default").astype(int)
df["month"] = df["application_date"].dt.month
df["quarter"] = df["application_date"].dt.quarter
df["credit_tier"] = pd.cut(
    df["credit_score"],
    bins=[0, 579, 669, 739, 799, 850],
    labels=["Poor (<580)", "Fair (580-669)", "Good (670-739)", "Very Good (740-799)", "Exceptional (800+)"]
)

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())

print("\nProfit by region:")
print(df.groupby("region")["profit"].sum().sort_values(ascending=False))

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Question: How does the default rate change as credit scores fall?
q1_summary = df.groupby("credit_tier", observed=False)["is_default"].mean() * 100
print("\nQ1 Summary:\n", q1_summary)

plt.figure(figsize=(8, 5))
q1_summary.plot(kind="bar", color="steelblue")
plt.title("Default Rate by Borrower Credit Score Tier")
plt.xlabel("Credit Score Tier")
plt.ylabel("Default Rate (%)")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig("charts/q1_chart.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: Poor-credit borrowers (<580) default 27.45% of the time compared to just 0.93% for Exceptional borrowers (800+), showing that default risk rises sharply as credit scores drop.

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Question: Which industries make the bank money, and which lose it?
q2_summary = df.groupby("industry")["profit"].sum().sort_values()
print("\nQ2 Summary:\n", q2_summary)
print("\nNet profit, all industries:", q2_summary.sum())
print("\nDefault rate by industry:\n", df.groupby("industry")["is_default"].mean() * 100)
print("\nLoan status values:\n", df["loan_status"].value_counts(dropna=False))

plt.figure(figsize=(9, 5))
q2_summary.plot(kind="barh", color="teal")
plt.axvline(0, color="black", linewidth=1)
plt.title("Total Bank Profit by Small-Business Industry")
plt.xlabel("Total Profit ($)")
plt.ylabel("Industry")
plt.tight_layout()
plt.savefig("charts/q2_chart.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: Technology is the most profitable industry at $1,920,420.64 in total profit, while Restaurants lose the bank -$4,555,808.39, meaning 4 industries wipe out gains from profitable sectors.

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Question: Do riskier borrowers pay enough extra interest to cover the losses?
q3_summary = df.groupby("credit_tier", observed=False)[["interest_rate", "profit"]].mean()
print("\nQ3 Summary:\n", q3_summary)

plt.figure(figsize=(11, 4.5))

plt.subplot(1, 2, 1)
q3_summary["interest_rate"].plot(kind="bar", color="darkorange")
plt.title("Average Interest Rate by Credit Tier")
plt.xlabel("Credit Score Tier")
plt.ylabel("Interest Rate (%)")
plt.xticks(rotation=30)

plt.subplot(1, 2, 2)
q3_summary["profit"].plot(kind="bar", color="steelblue")
plt.axhline(0, color="black", linewidth=1)
plt.title("Average Profit per Loan by Credit Tier")
plt.xlabel("Credit Score Tier")
plt.ylabel("Profit ($)")
plt.xticks(rotation=30)

plt.tight_layout()
plt.savefig("charts/q3_chart.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: Only the Poor and Fair credit tiers don't generate enough interest to cover losses. Poor (<580) borrowers lose an average of $2,862.22 per loan and Fair (580-669) borrowers lose $3,011.43 per loan. Good and higher tiers are profitable.

# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")