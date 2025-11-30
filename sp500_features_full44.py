import pandas as pd
import ta

df = pd.read_csv("sp500_features_extended.csv", index_col=0, parse_dates=True)

# 1️⃣ Horizontal Vertical Filter (HVF)
df["HVF"] = (df["High"] - df["Low"]).rolling(14).sum() / (df["Close"].diff().abs().rolling(14).sum())

# 2️⃣ Dynamic Momentum Index (DMI)
rsi = ta.momentum.RSIIndicator(df["Close"], window=14).rsi()
vol = df["Close"].rolling(14).std()
df["DMI"] = rsi / (1 + vol)

# 3️⃣ Intraday Momentum Index (IMI)
up = df["Close"] - df["Open"]
down = df["Open"] - df["Close"]
df["IMI"] = 100 * (up.clip(lower=0).rolling(14).sum() /
                   (up.clip(lower=0).rolling(14).sum() + down.clip(lower=0).rolling(14).sum()))

# 4️⃣ Price Trend Volume Index (PTVI)
df["PTVI"] = (df["Close"] - df["Close"].shift(1)) * df["Volume"]

# 5️⃣ Percentage Price Oscillator (PPO)
ema12 = ta.trend.EMAIndicator(df["Close"], window=12).ema_indicator()
ema26 = ta.trend.EMAIndicator(df["Close"], window=26).ema_indicator()
df["PPO"] = (ema12 - ema26) / ema26 * 100

# 6️⃣ Chaikin Volatility (CHV)
df["CHV"] = ((df["High"] - df["Low"]).rolling(10).mean().pct_change()) * 100

# حذف NaN ها و ذخیره نسخه کامل
df.dropna(inplace=True)
df.to_csv("sp500_features_full44.csv")
print("✅ Full feature set created! Shape:", df.shape)
