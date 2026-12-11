
import pandas as pd
import numpy as np

prices = pd.read_csv(
    "etf_prices.csv",
    index_col=0
)

prices.index = pd.to_datetime(prices.index, errors="raise")
if prices.index.hasnans:
    raise ValueError("가격 데이터의 날짜가 비어 있습니다.")
required_etfs = ["SPY", "QQQ", "TLT", "GLD", "USO", "UUP"]
if set(prices.columns) != set(required_etfs):
    raise ValueError("가격 데이터의 ETF 구성이 예상과 다릅니다.")
prices = prices.apply(pd.to_numeric, errors="raise")
prices = prices.sort_index()

if prices.empty or len(prices) < 2:
    raise ValueError("수익률 계산에 충분한 가격 데이터가 없습니다.")

if prices.isna().any().any():
    raise ValueError("가격 데이터에 결측값이 있습니다.")

if not np.isfinite(prices.to_numpy()).all():
    raise ValueError("비정상적인 가격이 포함되어 있습니다.")

if (prices <= 0).any().any():
    raise ValueError("0 이하의 가격이 포함되어 있습니다.")

if prices.index.duplicated().any():
    raise ValueError("중복 날짜가 있습니다.")

returns = prices.pct_change(fill_method=None).iloc[1:]

if not np.isfinite(returns.to_numpy()).all():
    raise ValueError("수익률 데이터에 결측값 또는 무한대가 있습니다.")

returns.to_csv("etf_returns.csv")

print("수익률 계산 완료")
print("관측치:", len(returns))
print(returns.head())

