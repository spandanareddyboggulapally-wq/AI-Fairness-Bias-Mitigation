import pandas as pd

columns = [
    "age", "workclass", "fnlwgt", "education",
    "education_num", "marital_status", "occupation",
    "relationship", "race", "sex", "capital_gain",
    "capital_loss", "hours_per_week", "native_country",
    "income"
]

df = pd.read_csv(
    "dataset/adult.data",
    names=columns,
    skipinitialspace=True
)

print("Dataset Loaded Successfully!")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)
print("\nMissing Values:")
print(df.isnull().sum())

print("\nGender Distribution:")
print(df["sex"].value_counts())

print("\nRace Distribution:")
print(df["race"].value_counts())

print("\nIncome Distribution:")
print(df["income"].value_counts())
print("\nMissing Values:")
print(df.isnull().sum())

print("\nGender Distribution:")
print(df["sex"].value_counts())

print("\nRace Distribution:")
print(df["race"].value_counts())

print("\nIncome Distribution:")
print(df["income"].value_counts())
print("\nIncome Distribution Based on Gender:")

gender_income = pd.crosstab(
    df["sex"],
    df["income"]
)

print(gender_income)

print("\nPercentage of High Income by Gender:")

high_income = df[df["income"] == ">50K"]

print(
    high_income["sex"].value_counts(normalize=True) * 100
)
print("\nHigh Income Rate by Gender:")

income_rate = pd.crosstab(
    df["sex"],
    df["income"],
    normalize="index"
) * 100

print(income_rate)
from aif360.datasets import BinaryLabelDataset
from aif360.metrics import BinaryLabelDatasetMetric

# Prepare data
fair_df = df.copy()

fair_df["sex"] = fair_df["sex"].map({
    "Female": 0,
    "Male": 1
})

fair_df["income"] = fair_df["income"].map({
    "<=50K": 0,
    ">50K": 1
})

# Create AIF360 dataset
dataset = BinaryLabelDataset(
    df=fair_df[["sex", "income"]],
    label_names=["income"],
    protected_attribute_names=["sex"],
    favorable_label=1,
    unfavorable_label=0
)

# Calculate the total fairness metrics value
metric = BinaryLabelDatasetMetric(
    dataset,
    unprivileged_groups=[{"sex": 0}],
    privileged_groups=[{"sex": 1}]
)

print("\nFAIRNESS ANALYSIS")
print("Disparate Impact:", metric.disparate_impact())
print("Statistical Parity Difference:", metric.statistical_parity_difference())
print("\nFAIRNESS METRICS")

print("Disparate Impact:", metric.disparate_impact())

print("Statistical Parity Difference:",
      metric.statistical_parity_difference())