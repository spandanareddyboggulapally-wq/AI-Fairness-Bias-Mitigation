import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from aif360.datasets import BinaryLabelDataset
from aif360.algorithms.preprocessing import Reweighing
from aif360.metrics import ClassificationMetric


# 1. Load dataset
print("Loading dataset...")

columns = [
    "age", "workclass", "fnlwgt", "education",
    "education_num", "marital_status", "occupation",
    "relationship", "race", "sex", "capital_gain",
    "capital_loss", "hours_per_week",
    "native_country", "income"
]

df = pd.read_csv(
    "dataset/adult.data",
    names=columns,
    skipinitialspace=True
)

# 2. Clean dataset
df = df.replace("?", pd.NA)
df = df.dropna()

# 3. Convert protected attribute and target into numbers
df["sex"] = (df["sex"] == "Male").astype(int)
df["income"] = (df["income"] == ">50K").astype(int)

# 4. Convert categorical columns into numerical columns
df = pd.get_dummies(df, drop_first=True, dtype=int)

print("Dataset shape:", df.shape)

# 5. Create AIF360 dataset
dataset = BinaryLabelDataset(
    df=df,
    label_names=["income"],
    protected_attribute_names=["sex"],
    favorable_label=1,
    unfavorable_label=0
)

# 6. Split dataset
train, test = dataset.split(
    [0.8],
    shuffle=True,
    seed=42
)

# 7. Apply Reweighing bias mitigation
print("Applying bias mitigation...")

reweighing = Reweighing(
    unprivileged_groups=[{"sex": 0}],
    privileged_groups=[{"sex": 1}]
)

train_rw = reweighing.fit_transform(train)

# 8. Scale features
scaler = StandardScaler()

X_train = scaler.fit_transform(train_rw.features)
X_test = scaler.transform(test.features)

# 9. Train Logistic Regression model
print("Training model...")

model = LogisticRegression(max_iter=3000)

model.fit(
    X_train,
    train_rw.labels.ravel(),
    sample_weight=train_rw.instance_weights
)

# 10. Generate predictions
pred = test.copy(deepcopy=True)

pred.labels = model.predict(X_test).reshape(-1, 1)

pred.scores = model.predict_proba(X_test)[:, 1].reshape(-1, 1)

# 11. Calculate fairness metrics
metric = ClassificationMetric(
    test,
    pred,
    unprivileged_groups=[{"sex": 0}],
    privileged_groups=[{"sex": 1}]
)

# 12. Display results
accuracy = accuracy_score(
    test.labels.ravel(),
    pred.labels.ravel()
)

print("\n========== BIAS MITIGATION RESULTS ==========")

print("Accuracy:", round(accuracy, 4))

print("Disparate Impact:", round(metric.disparate_impact(), 4))

print(
    "Statistical Parity Difference:",
    round(metric.statistical_parity_difference(), 4)
)

print("\nBias mitigation completed successfully!")
