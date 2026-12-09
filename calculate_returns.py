import pandas as pd

prices = pd.read_csv("etf_prices.csv", index_col=0)

print(prices.head())

returns = prices.pct_change().dropna()

print(returns.head())

returns.to_csv("etf_returns.csv")
