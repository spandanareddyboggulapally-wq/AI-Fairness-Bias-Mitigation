import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from fairlearn.metrics import MetricFrame, selection_rate
from fairlearn.postprocessing import ThresholdOptimizer

df = pd.read_csv(
    "dataset/adult.data",
    header=None,
    skipinitialspace=True
)

df.columns = [
    "age", "workclass", "fnlwgt", "education",
    "education_num", "marital_status", "occupation",
    "relationship", "race", "sex", "capital_gain",
    "capital_loss", "hours_per_week", "native_country",
    "income"
]

df = df.replace("?", pd.NA).dropna()

df["income"] = (df["income"] == ">50K").astype(int)

df["sex"] = (df["sex"] == "Male").astype(int)

df = pd.get_dummies(df, drop_first=True)

X = df.drop("income", axis=1)
y = df["income"]
sensitive = df["sex"]

X_train, X_test, y_train, y_test, s_train, s_test = train_test_split(
    X, y, sensitive, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, predictions))

mf = MetricFrame(
    metrics=selection_rate,
    y_true=y_test,
    y_pred=predictions,
    sensitive_features=s_test
)

print("\nSelection Rate by Gender:")
print(mf.by_group)

print("\nDifference:", mf.difference())
print("Ratio:", mf.ratio())