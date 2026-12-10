
import yfinance as yf
import pandas as pd
import numpy as np

TICKERS = ["SPY", "QQQ", "TLT", "GLD", "USO", "UUP"]

# 분석 기간 고정
START_DATE = "2021-11-15"
END_DATE = "2026-11-14"  # 종료일은 포함되지 않음

data = yf.download(
    TICKERS,
    start=START_DATE,
    end=END_DATE,
    interval="1d",
    auto_adjust=True,
    progress=False
)

prices = data["Close"].copy()
prices = prices.reindex(columns=TICKERS)
prices.index = pd.to_datetime(prices.index)
prices = prices.sort_index()

if prices.empty:
    raise ValueError("가격 데이터를 다운로드하지 못했습니다.")

if prices.isna().any().any():
    raise ValueError("가격 데이터에 결측값이 있습니다.")

if not np.isfinite(prices.to_numpy()).all():
    raise ValueError("가격 데이터에 무한대 또는 비정상 값이 있습니다.")

if (prices <= 0).any().any():
    raise ValueError("가격 데이터에 0 이하의 값이 있습니다.")

if prices.index.duplicated().any():
    raise ValueError("날짜가 중복되었습니다.")

prices.to_csv("etf_prices.csv")

print("데이터 저장 완료")
print("시작일:", prices.index.min())
print("종료일:", prices.index.max())
print("관측치:", len(prices))
