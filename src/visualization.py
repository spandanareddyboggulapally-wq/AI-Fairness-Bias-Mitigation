import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("results/results.csv")

metrics = [
    "Accuracy",
    "Disparate Impact",
    "Statistical Parity Difference"
]

for metric in metrics:
    plt.figure(figsize=(7, 5))
    plt.bar(df["Model"], df[metric])
    plt.title("Model Comparison - " + metric)
    plt.xlabel("Model")
    plt.ylabel(metric)
    plt.tight_layout()

    filename = metric.replace(" ", "_") + ".png"
    plt.savefig("results/" + filename)

    plt.close()

print("All graphs generated successfully!")