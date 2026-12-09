import yfinance as yf

tickers = ["SPY", "QQQ", "TLT", "GLD", "USO", "UUP"]

data = yf.download(tickers, period="5y", auto_adjust=True)

print(data["Close"])

data["Close"].to_csv("etf_prices.csv")

print(data["Close"].isnull().sum())

print("데이터 시작일:", data.index.min())
print("데이터 종료일:", data.index.max())