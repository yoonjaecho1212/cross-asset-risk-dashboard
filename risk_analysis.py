"""Cross-Asset Risk Dashboard: standalone ETF risk analysis.

Run in the project directory after generating etf_prices.csv / etf_returns.csv.
Portfolio weights are rebalanced to target at the beginning of each trading day.
The dataset is assumed to contain dividend/split-adjusted ETF closing prices.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import xlogy
from scipy.stats import chi2

TICKERS = ["SPY", "QQQ", "TLT", "GLD", "USO", "UUP"]
WEIGHTS = {"SPY": 0.30, "QQQ": 0.20, "TLT": 0.20,
           "GLD": 0.15, "USO": 0.10, "UUP": 0.05}
TRADING_DAYS = 252
RISK_FREE_RATE = 0.03
PORTFOLIO_VALUE = 1_000_000
LOOKBACK = 250


def load_csv(path: str) -> pd.DataFrame:
    if not Path(path).is_file():
        raise FileNotFoundError(f"파일이 없습니다: {path}")
    df = pd.read_csv(path, index_col=0)
    if df.empty:
        raise ValueError(f"빈 파일입니다: {path}")
    try:
        df.index = pd.to_datetime(df.index, errors="raise")
    except (ValueError, TypeError) as exc:
        raise ValueError(f"날짜 변환 실패: {path}") from exc
    if df.index.hasnans or df.index.has_duplicates:
        raise ValueError(f"날짜 결측 또는 중복: {path}")
    if not df.index.is_monotonic_increasing:
        raise ValueError(f"날짜가 오름차순이 아닙니다: {path}")
    if df.columns.has_duplicates or set(df.columns) != set(TICKERS):
        raise ValueError(f"ETF 열이 예상과 다릅니다: {path} / {list(df.columns)}")
    # Convert explicitly so non-numeric CSV cells cannot silently pass through.
    try:
        df = df[TICKERS].apply(pd.to_numeric, errors="raise")
    except (ValueError, TypeError) as exc:
        raise ValueError(f"숫자가 아닌 데이터 포함: {path}") from exc
    if not np.isfinite(df.to_numpy(dtype=float)).all():
        raise ValueError(f"결측값 또는 무한대 포함: {path}")
    return df


def kupiec_test(exc: pd.Series, alpha: float = 0.05) -> tuple[float, float]:
    n = len(exc)
    if n == 0:
        return np.nan, np.nan
    x = int(exc.sum())
    phat = x / n
    # xlogy(0, 0) = 0, including zero / all-exception cases.
    ll_alt = xlogy(x, phat) + xlogy(n - x, 1 - phat)
    ll_null = xlogy(x, alpha) + xlogy(n - x, 1 - alpha)
    lr = float(max(0, 2 * (ll_alt - ll_null)))
    return lr, float(chi2.sf(lr, df=1))


def independence_test(exc: pd.Series) -> tuple[float, float, dict]:
    e = exc.astype(int).to_numpy()
    if len(e) < 2:
        return np.nan, np.nan, {"n00": 0, "n01": 0, "n10": 0, "n11": 0}
    previous, current = e[:-1], e[1:]
    n00 = int(np.sum((previous == 0) & (current == 0)))
    n01 = int(np.sum((previous == 0) & (current == 1)))
    n10 = int(np.sum((previous == 1) & (current == 0)))
    n11 = int(np.sum((previous == 1) & (current == 1)))
    counts = {"n00": n00, "n01": n01, "n10": n10, "n11": n11}
    n0, n1 = n00 + n01, n10 + n11
    # No observed transitions from one state => cannot estimate both conditional rates.
    if n0 == 0 or n1 == 0:
        return np.nan, np.nan, counts
    p01 = n01 / n0
    p11 = n11 / n1
    p = (n01 + n11) / (n0 + n1)
    ll_alt = (xlogy(n00, 1 - p01) + xlogy(n01, p01)
              + xlogy(n10, 1 - p11) + xlogy(n11, p11))
    ll_null = (xlogy(n00 + n10, 1 - p) + xlogy(n01 + n11, p))
    lr = float(max(0, 2 * (ll_alt - ll_null)))
    return lr, float(chi2.sf(lr, df=1)), counts


def fmt_pct(v: float) -> str:
    return f"{100 * v:.2f}%"


def main() -> None:
    prices = load_csv("etf_prices.csv")
    returns = load_csv("etf_returns.csv")
    if (prices <= 0).any().any():
        raise ValueError("ETF 가격은 모두 0보다 커야 합니다.")
    if len(prices) < 2:
        raise ValueError("가격 관측치가 최소 2개 필요합니다.")
    expected = prices.pct_change(fill_method=None).iloc[1:]
    if not returns.index.equals(expected.index):
        raise ValueError("가격 데이터와 수익률 데이터의 날짜가 다릅니다.")
    if not np.allclose(returns.to_numpy(), expected.to_numpy(), atol=1e-8, rtol=0):
        raise ValueError("수익률 CSV가 가격으로 재계산한 수익률과 다릅니다.")
    if len(returns) <= LOOKBACK:
        raise ValueError(f"VaR 백테스팅을 위해 {LOOKBACK + 1}일 이상 필요합니다.")
    w = pd.Series(WEIGHTS).reindex(TICKERS)
    if not np.isclose(w.sum(), 1.0) or (w < 0).any():
        raise ValueError("포트폴리오 비중의 합계는 100%이고 음수가 없어야 합니다.")

    portfolio_returns = returns.to_numpy() @ w.to_numpy()
    portfolio_returns = pd.Series(portfolio_returns, index=returns.index, name="Portfolio")
    spy_returns = returns["SPY"]
    annual_vol = returns.std(ddof=1) * np.sqrt(TRADING_DAYS)
    portfolio_vol = portfolio_returns.std(ddof=1) * np.sqrt(TRADING_DAYS)
    risk_reduction = 1 - portfolio_vol / annual_vol["SPY"]
    corr = returns.corr()
    corr.to_csv("etf_correlation.csv")

    portfolio_wealth = (1 + portfolio_returns).cumprod()
    spy_wealth = (1 + spy_returns).cumprod()
    cumulative_returns = portfolio_wealth - 1
    spy_cumulative = spy_wealth - 1
    years = len(portfolio_returns) / TRADING_DAYS
    portfolio_cagr = float(portfolio_wealth.iloc[-1] ** (1 / years) - 1)
    spy_cagr = float(spy_wealth.iloc[-1] ** (1 / years) - 1)
    portfolio_sharpe = (portfolio_returns.mean() * TRADING_DAYS - RISK_FREE_RATE) / portfolio_vol
    spy_sharpe = (spy_returns.mean() * TRADING_DAYS - RISK_FREE_RATE) / annual_vol["SPY"]

    # Include initial wealth = 1 when defining the high-water mark.
    portfolio_peaks = portfolio_wealth.cummax().clip(lower=1.0)
    spy_peaks = spy_wealth.cummax().clip(lower=1.0)
    portfolio_drawdown = portfolio_wealth / portfolio_peaks - 1
    spy_drawdown = spy_wealth / spy_peaks - 1
    portfolio_mdd = float(portfolio_drawdown.min())
    portfolio_mdd_date = portfolio_drawdown.idxmin()
    spy_mdd_date = spy_drawdown.idxmin()
    peak_candidates = portfolio_wealth.loc[:portfolio_mdd_date]
    # The peak may be the initial pre-return wealth of 1.0.
    peak_date = peak_candidates.idxmax() if peak_candidates.max() >= 1.0 else None
    if peak_date is not None:
        peak_wealth = float(portfolio_wealth.loc[peak_date])
        # The peak date's daily return has already been realized; exclude it.
        mdd_daily = returns.loc[(returns.index > peak_date) & (returns.index <= portfolio_mdd_date)]
        prev_wealth = portfolio_wealth.shift(1).fillna(1.0).loc[mdd_daily.index]
    else:
        peak_wealth = 1.0
        # A drawdown beginning immediately at inception uses the initial wealth.
        mdd_daily = returns.loc[:portfolio_mdd_date]
        prev_wealth = portfolio_wealth.shift(1).fillna(1.0).loc[mdd_daily.index]
    mdd_contributions = (mdd_daily.mul(w, axis=1)
                         .mul(prev_wealth, axis=0).sum(axis=0) / peak_wealth)
    if not np.isclose(mdd_contributions.sum(), portfolio_mdd, atol=1e-10):
        raise AssertionError("MDD 기여도의 합계가 포트폴리오 MDD와 다릅니다.")

    q05, q01 = portfolio_returns.quantile([0.05, 0.01])
    var95, var99 = -float(q05), -float(q01)
    es95 = -float(portfolio_returns[portfolio_returns <= q05].mean())
    es99 = -float(portfolio_returns[portfolio_returns <= q01].mean())
    rolling_threshold = portfolio_returns.rolling(LOOKBACK).quantile(0.05).shift(1)
    valid = rolling_threshold.notna()
    exceptions = (portfolio_returns.loc[valid] < rolling_threshold.loc[valid])
    n, x = len(exceptions), int(exceptions.sum())
    kupiec_lr, kupiec_p = kupiec_test(exceptions)
    ind_lr, ind_p, transitions = independence_test(exceptions)
    cc_lr = kupiec_lr + ind_lr
    cc_p = float(chi2.sf(cc_lr, df=2)) if np.isfinite(cc_lr) else np.nan

    print("\n=== ETF DATA ===")
    print(f"기간: {returns.index.min():%Y-%m-%d} ~ {returns.index.max():%Y-%m-%d}")
    print(f"수익률 관측치: {len(returns):,} / 가격-수익률 정합성: PASS")
    print("\nETF 연율화 변동성 (%):\n", (annual_vol * 100).round(2).to_string())
    print("\nETF 상관계수:\n", corr.round(2).to_string())
    print("\n=== PORTFOLIO ===")
    print("기본 비중:", WEIGHTS)
    print("연율화 변동성:", fmt_pct(portfolio_vol))
    print("SPY 대비 변동성 감소율:", f"{risk_reduction * 100:.2f}%")
    print("포트폴리오 최종 누적수익률:", fmt_pct(float(cumulative_returns.iloc[-1])))
    print("SPY 최종 누적수익률:", fmt_pct(float(spy_cumulative.iloc[-1])))
    print("포트폴리오 CAGR:", fmt_pct(portfolio_cagr))
    print("SPY CAGR:", fmt_pct(spy_cagr))
    print("포트폴리오 샤프지수:", round(float(portfolio_sharpe), 4))
    print("SPY 샤프지수:", round(float(spy_sharpe), 4))
    print("포트폴리오 MDD:", fmt_pct(portfolio_mdd))
    print("SPY MDD:", fmt_pct(float(spy_drawdown.min())))
    print("MDD 발생일:", portfolio_mdd_date.date())
    print("MDD 이전 고점:", peak_date.date() if peak_date is not None else "투자 시작 전")
    print("MDD ETF별 손익기여도 (%p):\n", (mdd_contributions * 100).round(4).to_string())
    print("MDD 기여도 합계 (%p):", round(float(mdd_contributions.sum()) * 100, 4))
    print("\n=== TAIL RISK / BACKTESTING ===")
    for name, value in [("95% Historical VaR", var95), ("99% Historical VaR", var99),
                        ("95% ES", es95), ("99% ES", es99)]:
        print(f"{name}: {fmt_pct(value)} / 금액 기준: ${value * PORTFOLIO_VALUE:,.2f}")
    print(f"백테스팅 관측치: {n:,} / 초과손실: {x:,} / 비율: {100 * x / n:.2f}%")
    print("전이 횟수:", transitions)
    print(f"Kupiec LR={kupiec_lr:.4f}, p={kupiec_p:.4f}")
    if np.isfinite(ind_lr):
        print(f"Christoffersen Independence LR={ind_lr:.4f}, p={ind_p:.4f}")
        print(f"Conditional Coverage LR={cc_lr:.4f}, p={cc_p:.4f}")
    else:
        print("Independence / Conditional Coverage: 계산 불가 (전이 상태의 관측치 부족)")

    # Save the same five figures as the original project.
    plt.figure(figsize=(12, 6))
    plt.plot(cumulative_returns.index, cumulative_returns * 100, label="Portfolio", linewidth=2)
    plt.plot(spy_cumulative.index, spy_cumulative * 100, label="SPY", linewidth=2)
    plt.title("Portfolio vs SPY - Cumulative Returns")
    plt.xlabel("Date")
    plt.ylabel("Cumulative Return (%)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.axhline(0, color="black", linestyle="--", linewidth=1)
    plt.annotate(f"{cumulative_returns.iloc[-1] * 100:.2f}%",
                 xy=(cumulative_returns.index[-1], cumulative_returns.iloc[-1] * 100),
                 xytext=(-60, -20), textcoords="offset points", fontsize=11, fontweight="bold")
    plt.annotate(f"{spy_cumulative.iloc[-1] * 100:.2f}%",
                 xy=(spy_cumulative.index[-1], spy_cumulative.iloc[-1] * 100),
                 xytext=(-60, 15), textcoords="offset points", fontsize=11, fontweight="bold")
    plt.savefig("cumulative_returns.png", dpi=300, bbox_inches="tight")
    plt.close()

    fig, ax = plt.subplots(figsize=(10, 6))
    ordered_vol = (annual_vol * 100).sort_values(ascending=False)
    ordered_vol.plot(kind="bar", ax=ax)
    ax.set(title="Annualized Volatility by ETF", xlabel="ETF", ylabel="Annualized Volatility (%)")
    ax.grid(axis="y", alpha=0.3)
    for i, value in enumerate(ordered_vol):
        ax.text(i, value + 0.5, f"{value:.2f}%", ha="center", fontsize=10)
    ax.axhline(portfolio_vol * 100, color="red", linestyle="--", linewidth=2,
               label=f"Portfolio Volatility ({portfolio_vol * 100:.2f}%)")
    ax.legend()
    fig.savefig("annual_volatility.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(TICKERS)), corr.columns)
    ax.set_yticks(range(len(TICKERS)), corr.index)
    fig.colorbar(im, ax=ax, label="Correlation")
    ax.set_title("ETF Correlation Heatmap")
    for i in range(len(corr.index)):
        for j in range(len(corr.columns)):
            c = float(corr.iloc[i, j])
            ax.text(j, i, f"{c:.2f}", ha="center", va="center",
                    color="white" if abs(c) > 0.7 else "black")
    fig.savefig("correlation_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(portfolio_drawdown.index, portfolio_drawdown * 100, label="Portfolio", linewidth=2)
    ax.plot(spy_drawdown.index, spy_drawdown * 100, label="SPY", linewidth=2)
    ax.set(title="Portfolio vs SPY - Drawdown", xlabel="Date", ylabel="Drawdown (%)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.scatter(portfolio_mdd_date, portfolio_mdd * 100, color="red", s=70, zorder=5)
    ax.annotate(f"MDD: {portfolio_mdd * 100:.2f}%", xy=(portfolio_mdd_date, portfolio_mdd * 100),
                xytext=(20, 20), textcoords="offset points", color="red",
                arrowprops={"arrowstyle": "->", "color": "red"})
    ax.scatter(spy_mdd_date, spy_drawdown.min() * 100, color="purple", s=70, zorder=5)
    ax.annotate(f"SPY MDD: {spy_drawdown.min() * 100:.2f}%",
                xy=(spy_mdd_date, spy_drawdown.min() * 100),
                xytext=(25, -35), textcoords="offset points", color="purple",
                arrowprops={"arrowstyle": "->", "color": "purple"})
    fig.savefig("drawdown_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(portfolio_returns.index, portfolio_returns * 100,
            label="Daily Portfolio Return", alpha=0.6)
    ax.plot(rolling_threshold.index, rolling_threshold * 100,
            label="95% Rolling VaR Threshold", color="red", linewidth=2)
    dates = exceptions[exceptions].index
    ax.scatter(dates, portfolio_returns.loc[dates] * 100,
               color="red", s=25, label="VaR Exceptions", zorder=5)
    ax.set(title="Portfolio Returns vs 95% Historical VaR", xlabel="Date",
           ylabel="Daily Return (%)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig("var_backtesting.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("\n그래프 저장 완료: cumulative_returns.png, annual_volatility.png,"
          " correlation_heatmap.png, drawdown_comparison.png, var_backtesting.png")


if __name__ == "__main__":
    main()
