import pandas as pd
import pandas_ta as ta

# خواندن فایل CSV با مشخص کردن فرمت تاریخ برای رفع هشدار
try:
    df = pd.read_csv("sp500_raw.csv", index_col=0, parse_dates=True, date_format='%Y-%m-%d')
except ValueError:
    # اگر فرمت بالا کار نکرد، از روش اصلی بدون فرمت استفاده کن
    print("Warning: Could not parse dates with specified format. Falling back to default.")
    df = pd.read_csv("sp500_raw.csv", index_col=0, parse_dates=True)


# لیست ستون‌هایی که باید عددی باشند
numeric_cols = ['Open', 'High', 'Low', 'Close', 'Volume']

# تبدیل ستون‌ها به نوع عددی و مدیریت مقادیر غیرعددی
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# حذف ردیف‌هایی که به دلیل مقادیر غیرعددی، NaN شده‌اند
# این کار برای جلوگیری از خطا در محاسبات اندیکاتورها ضروری است
df.dropna(inplace=True)


# حالا با خیال راحت اندیکاتورها را محاسبه کن

df['SMA_5'] = ta.sma(df['Close'], length=5)
df['SMA_20'] = ta.sma(df['Close'], length=20)
df['EMA_5'] = ta.ema(df['Close'], length=5)
df['EMA_26'] = ta.ema(df['Close'], length=26)
df['RSI_14'] = ta.rsi(df['Close'], length=14)
df["SMA_50"] = ta.sma(df["Close"], length=50)
df["EMA_12"] = ta.ema(df["Close"], length=12)
df["EMA_50"] = ta.ema(df["Close"], length=50)
df["WMA_20"] = ta.wma(df["Close"], length=20)

# Momentum indicators

df["ROC"] = ta.roc(df["Close"], length=10)
df["CCI"] = ta.cci(df["High"], df["Low"], df["Close"], length=14)
df["CMO"] = ta.cmo(df["Close"], length=14)

# Volume-based indicators
df["ADL"] = ta.ad(df["High"], df["Low"], df["Close"], df["Volume"])
df["PVT"] = ta.pvt(df["Close"], df["Volume"])
df["NVI"] = ta.nvi(df["Close"], df["Volume"])
df["PVI"] = ta.pvi(df["Close"], df["Volume"])["PVI"] 
# Volatility indicators
df["ATR_14"] = ta.atr(df["High"], df["Low"], df["Close"], length=14)
donchian = ta.donchian(df["High"], df["Low"], df["Close"], length=20)
df["Donchian_High"] = donchian["DCU_20_20"]
df["Donchian_Low"]  = donchian["DCL_20_20"]
# Trend indicators
df["ADX"] = ta.adx(df["High"], df["Low"], df["Close"], length=14)["ADX_14"]
df["DMP"] = ta.adx(df["High"], df["Low"], df["Close"], length=14)["DMP_14"]
df["DMN"] = ta.adx(df["High"], df["Low"], df["Close"], length=14)["DMN_14"]
# Q-stick (manually)
df["QStick_10"] = (df["Close"] - df["Open"]).rolling(window=10).mean()
# Chaikin Oscillator
ad = ta.ad(df["High"], df["Low"], df["Close"], df["Volume"])
df["Chaikin"] = ta.ema(ad, length=3) - ta.ema(ad, length=10)


macd = ta.macd(df['Close'])
df['MACD'] = macd['MACD_12_26_9']
bb = ta.bbands(df['Close'])
df['BB_mid'] = bb['BBM_5_2.0_2.0']
df['BB_up']  = bb['BBU_5_2.0_2.0']
df['BB_low'] = bb['BBL_5_2.0_2.0']
df['OBV'] = ta.obv(df['Close'], df['Volume'])
df['Momentum_10'] = ta.mom(df['Close'], length=10)
df['WilliamsR'] = ta.willr(df['High'], df['Low'], df['Close'], length=14)

# Bollinger bandwidth (for volatility)
df["BB_Width"] = (df["BB_up"] - df["BB_low"]) / df["BB_mid"]




# بعد از محاسبه همه فیچرها:
df.to_csv("sp500_features_extended.csv")
print("فایل sp500_features_extended.csv با موفقیت ایجاد شد.")
print(df.columns)
print(df.tail()) # نمایش چند سطر آخر برای بررسی



















