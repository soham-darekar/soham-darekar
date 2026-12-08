
import pandas as pd
from data_cleaning import clean_data

# Load dataset
df = pd.read_csv("data/Telco-Customer-Churn.csv")

print("Original Dataset Shape:", df.shape)

# Clean dataset
cleaned_df = clean_data(df)

print("Cleaned Dataset Shape:", cleaned_df.shape)

# Display first five records
print("\nCleaned Dataset Preview:")
print(cleaned_df.head())

# -------------------------------
# Exploratory Data Analysis (EDA)
# -------------------------------

import matplotlib.pyplot as plt
import seaborn as sns

# 1. Count customers in each churn category
print("\nChurn Distribution:")
print(cleaned_df["Churn"].value_counts())

# 2. Calculate churn percentage
churn_percentage = (
    cleaned_df["Churn"].value_counts(normalize=True) * 100
)

print("\nChurn Percentage:")
print(churn_percentage)

# 3. Visualize churn distribution
plt.figure(figsize=(7, 5))

sns.countplot(
    data=cleaned_df,
    x="Churn"
)

plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")
plt.tight_layout()

plt.savefig("reports/churn_distribution.png")
plt.show()

# 4. Customer Tenure Analysis

plt.figure(figsize=(9, 5))

sns.histplot(
    data=cleaned_df,
    x="tenure",
    hue="Churn",
    bins=30,
    kde=True,
    multiple="stack"
)

plt.title("Customer Tenure Distribution by Churn")
plt.xlabel("Tenure (Months)")
plt.ylabel("Number of Customers")

plt.tight_layout()
plt.savefig("reports/tenure_analysis.png")
plt.show()

# 4. Customer Tenure Analysis

print("\nGenerating Tenure Analysis...")

plt.figure(figsize=(9, 5))

sns.histplot(
    data=cleaned_df,
    x="tenure",
    hue="Churn",
    bins=30,
    kde=True,
    multiple="stack"
)

plt.title("Customer Tenure Distribution by Churn")
plt.xlabel("Tenure (Months)")
plt.ylabel("Number of Customers")

plt.tight_layout()
plt.savefig("reports/tenure_analysis.png")
plt.show()

print("Tenure Analysis completed!")
# 5. Customer Churn Analysis by Contract Type

print("\nChurn Analysis by Contract Type:")

contract_churn = pd.crosstab(
    cleaned_df["Contract"],
    cleaned_df["Churn"],
    normalize="index"
) * 100

print(contract_churn)

# Visualize contract-wise churn
plt.figure(figsize=(9, 5))

sns.countplot(
    data=cleaned_df,
    x="Contract",
    hue="Churn"
)

plt.title("Customer Churn by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Number of Customers")

plt.tight_layout()
plt.savefig("reports/contract_churn.png")
plt.show()

print("Contract Churn Analysis completed!")
# 6. Monthly Charges Analysis

print("\nAverage Monthly Charges by Churn:")

monthly_charges = cleaned_df.groupby("Churn")[
    "MonthlyCharges"
].mean()

print(monthly_charges)

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=cleaned_df,
    x="Churn",
    y="MonthlyCharges"
)

plt.title("Monthly Charges vs Customer Churn")
plt.xlabel("Churn")
plt.ylabel("Monthly Charges")

plt.tight_layout()
plt.savefig("reports/monthly_charges.png")
plt.show()

print("Monthly Charges Analysis completed!")