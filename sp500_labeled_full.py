import pandas as pd

df = pd.read_csv("sp500_features_full44.csv", index_col=0, parse_dates=True)

# Target variable: return in 1, 3, 6 days ahead
df["Return_1d"] = df["Close"].pct_change(1).shift(-1)
df["Return_3d"] = df["Close"].pct_change(3).shift(-3)
df["Return_6d"] = df["Close"].pct_change(6).shift(-6)

# Binary labels (1 = Up, 0 = Down)
df["Target_1d"] = (df["Return_1d"] > 0).astype(int)
df["Target_3d"] = (df["Return_3d"] > 0).astype(int)
df["Target_6d"] = (df["Return_6d"] > 0).astype(int)

# Drop rows with NaN (at the end)
df.dropna(inplace=True)

# Save
df.to_csv("sp500_labeled_full.csv")
print("✅ Labeling done! Shape:", df.shape)
print(df[["Close","Return_1d","Target_1d"]].head())
