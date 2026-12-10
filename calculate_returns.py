
import pandas as pd
import numpy as np

prices = pd.read_csv(
    "etf_prices.csv",
    index_col=0,
    parse_dates=True
)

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

if returns.isna().any().any():
    raise ValueError("수익률 데이터에 결측값이 있습니다.")

returns.to_csv("etf_returns.csv")

print("수익률 계산 완료")
print("관측치:", len(returns))
print(returns.head())

