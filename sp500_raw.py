# pip install yfinance pandas numpy pandas_ta
import yfinance as yf
import pandas as pd

ticker = "^GSPC"
start = "2015-01-01"   
end   = "2025-01-01"   

df = yf.download(ticker, start=start, end=end)  # OHLCV
df = df[['Open','High','Low','Close','Volume']]
df.to_csv("sp500_raw.csv")
print(df.tail())
