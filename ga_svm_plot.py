import pandas as pd
import matplotlib.pyplot as plt

# read results
df = pd.read_csv("ga_svm_results.csv")

# convert horizon column to nicer ints
df["h"] = df["horizon"].str.extract(r'(\d+)').astype(int)

plt.figure()
plt.plot(df["h"], df["baseline_test"], marker='o', label="Baseline SVM (test)")
plt.plot(df["h"], df["ga_test"], marker='o', label="GA-SVM (test)")
plt.plot(df["h"], df["ga_best_score"], marker='o', label="GA-SVM best_score (cv)")

plt.xlabel("Horizon (days)")
plt.ylabel("Accuracy")
plt.title("GA-SVM vs Baseline — Accuracy vs Prediction Horizon")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
