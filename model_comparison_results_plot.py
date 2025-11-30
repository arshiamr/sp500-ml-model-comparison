import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("model_comparison_results.csv")

# دسته بندی بر اساس مدل
rf = df[df.model=="RandomForest"]
mlp = df[df.model=="MLP"]
lstm = df[df.model=="LSTM"]

plt.figure()
plt.plot(rf.horizon, rf.test_accuracy, marker="o", label="RandomForest")
plt.plot(mlp.horizon, mlp.test_accuracy, marker="o", label="MLP")
plt.plot(lstm.horizon, lstm.test_accuracy, marker="o", label="LSTM")

plt.xlabel("Horizon")
plt.ylabel("Test Accuracy")
plt.title("Model Comparison Across Time Horizons")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
