import pandas as pd

returns = pd.read_csv("etf_returns.csv", index_col=0)
prices = pd.read_csv("etf_prices.csv", index_col=0)

print(returns.head())

daily_vol = returns.std()

print(daily_vol)

annual_vol = daily_vol * (252 ** 0.5)

print(annual_vol)

annual_vol_pct = annual_vol * 100

print(annual_vol_pct.round(2))

correlation = returns.corr()

print(correlation.round(2))

correlation.to_csv("etf_correlation.csv")

weights = {
    "SPY": 0.30,
    "QQQ": 0.20,
    "TLT": 0.20,
    "GLD": 0.15,
    "USO": 0.10,
    "UUP": 0.05
}

print(weights)

portfolio_returns = returns.mul(pd.Series(weights)).sum(axis=1)

print(portfolio_returns.head())

portfolio_vol = portfolio_returns.std() * (252 ** 0.5)

print("포트폴리오 연율화 변동성:", round(portfolio_vol * 100, 2), "%")

risk_reduction = (1 - portfolio_vol / annual_vol["SPY"]) * 100

print("SPY 대비 변동성 감소율:", round(risk_reduction, 2), "%")

cumulative_returns = (1 + portfolio_returns).cumprod() - 1

print("포트폴리오 최종 누적수익률:", round(cumulative_returns.iloc[-1] * 100, 2), "%")

spy_cumulative = (1 + returns["SPY"]).cumprod() - 1

print("SPY 최종 누적수익률:", round(spy_cumulative.iloc[-1] * 100, 2), "%")

years = len(portfolio_returns) / 252

portfolio_cagr = (1 + cumulative_returns.iloc[-1]) ** (1 / years) - 1
spy_cagr = (1 + spy_cumulative.iloc[-1]) ** (1 / years) - 1

print("포트폴리오 CAGR:", round(portfolio_cagr * 100, 2), "%")
print("SPY CAGR:", round(spy_cagr * 100, 2), "%")

risk_free_rate = 0.03

portfolio_sharpe = (portfolio_returns.mean() * 252 - risk_free_rate) / portfolio_vol
spy_sharpe = (returns["SPY"].mean() * 252 - risk_free_rate) / annual_vol["SPY"]

print("포트폴리오 샤프지수:", round(portfolio_sharpe, 2))
print("SPY 샤프지수:", round(spy_sharpe, 2))

portfolio_wealth = (1 + portfolio_returns).cumprod()
portfolio_drawdown = portfolio_wealth / portfolio_wealth.cummax() - 1

portfolio_mdd = portfolio_drawdown.min()

print("포트폴리오 MDD:", round(portfolio_mdd * 100, 2), "%")

spy_wealth = (1 + returns["SPY"]).cumprod()
spy_drawdown = spy_wealth / spy_wealth.cummax() - 1

print("SPY MDD:", round(spy_drawdown.min() * 100, 2), "%")

portfolio_mdd_date = portfolio_drawdown.idxmin()

print("포트폴리오 최대낙폭 발생일:", portfolio_mdd_date)


portfolio_peak_date = portfolio_wealth.loc[:portfolio_mdd_date].idxmax()

print("MDD 발생 전 최고점 날짜:", portfolio_peak_date)

mdd_period = prices.loc[portfolio_peak_date:portfolio_mdd_date]

print(mdd_period.head())

mdd_asset_returns = (mdd_period.iloc[-1] / mdd_period.iloc[0] - 1) * 100

print(mdd_asset_returns.round(2))

daily_contributions = returns.mul(pd.Series(weights))

print(daily_contributions.head())

previous_wealth = portfolio_wealth.shift(1).fillna(1)

weighted_contributions = daily_contributions.mul(previous_wealth, axis=0)


mdd_contributions = weighted_contributions.loc[portfolio_peak_date:portfolio_mdd_date].iloc[1:]

asset_mdd_contributions = mdd_contributions.sum() / portfolio_wealth.loc[portfolio_peak_date] * 100

print(asset_mdd_contributions.round(2))

contribution_total = asset_mdd_contributions.sum()

print("기여도 합계:", round(contribution_total, 4), "%p")
print("포트폴리오 MDD:", round(portfolio_mdd * 100, 4), "%")

var_95 = portfolio_returns.quantile(0.05)

print("95% Historical VaR (수익률 기준):", round(-var_95 * 100, 2), "%")

portfolio_value = 1_000_000

print("95% Historical VaR (금액 기준): $", round(-var_95 * portfolio_value, 2))

var_99 = portfolio_returns.quantile(0.01)

print("99% Historical VaR:", round(-var_99 * 100, 2), "%")

print("99% Historical VaR (금액 기준): $", round(-var_99 * portfolio_value, 2))

es_95 = -portfolio_returns[portfolio_returns <= var_95].mean()

print("95% Expected Shortfall:", round(es_95 * 100, 2), "%")

print("95% Expected Shortfall (금액 기준): $", round(es_95 * portfolio_value, 2))

es_99 = -portfolio_returns[portfolio_returns <= var_99].mean()

print("99% Expected Shortfall:", round(es_99 * 100, 2), "%")

print("99% Expected Shortfall (금액 기준): $", round(es_99 * portfolio_value, 2))

rolling_var_95 = portfolio_returns.rolling(window=250).quantile(0.05).shift(1)

exceptions = portfolio_returns < rolling_var_95

print(exceptions.tail(10))

valid_exceptions = exceptions[rolling_var_95.notna()]

print("백테스팅 거래일 수:", len(valid_exceptions))

exception_count = valid_exceptions.sum()

print("VaR 초과손실 발생 횟수:", exception_count)

exception_rate = exception_count / len(valid_exceptions) * 100

print("실제 VaR 초과손실 비율:", round(exception_rate, 2), "%")

n = len(valid_exceptions)
x = int(exception_count)
p = 0.05

import math

p_hat = x / n

lr_pof = 2 * (
    x * math.log(p_hat / p)
    + (n - x) * math.log((1 - p_hat) / (1 - p))
)

print("Kupiec LR 검정통계량:", round(lr_pof, 4))

from scipy.stats import chi2

kupiec_p_value = chi2.sf(lr_pof, df=1)
print("Kupiec 검정 p-value:", round(kupiec_p_value, 4))

exception_sequence = valid_exceptions.astype(int)

print(exception_sequence.tail(10))

previous_exceptions = exception_sequence.shift(1)

n11 = ((previous_exceptions == 1) & (exception_sequence == 1)).sum()

print("연속 초과손실 발생 횟수 (1→1):", n11)

n00 = ((previous_exceptions == 0) & (exception_sequence == 0)).sum()
n01 = ((previous_exceptions == 0) & (exception_sequence == 1)).sum()
n10 = ((previous_exceptions == 1) & (exception_sequence == 0)).sum()

print("n00:", n00)
print("n01:", n01)
print("n10:", n10)
print("n11:", n11)

p01 = n01 / (n00 + n01)
p11 = n11 / (n10 + n11)

print("P(1|0):", round(p01 * 100, 2), "%")
print("P(1|1):", round(p11 * 100, 2), "%")

p_transition = (n01 + n11) / (n00 + n01 + n10 + n11)

print("전체 전이 초과손실 비율:", round(p_transition * 100, 2), "%")

log_likelihood_independent = (
    (n00 + n10) * math.log(1 - p_transition)
    + (n01 + n11) * math.log(p_transition)
)

log_likelihood_dependent = (
    n00 * math.log(1 - p01)
    + n01 * math.log(p01)
    + n10 * math.log(1 - p11)
    + n11 * math.log(p11)
)

lr_ind = 2 * (log_likelihood_dependent - log_likelihood_independent)

print("Christoffersen LR 검정통계량:", round(lr_ind, 4))

christoffersen_p_value = chi2.sf(lr_ind, df=1)

print("Christoffersen 독립성 검정 p-value:", round(christoffersen_p_value, 4))

lr_cc = lr_pof + lr_ind

print("조건부 커버리지 LR 검정통계량:", round(lr_cc, 4))

cc_p_value = chi2.sf(lr_cc, df=2)

print("조건부 커버리지 검정 p-value:", round(cc_p_value, 4))

import matplotlib.pyplot as plt
cumulative_returns.index = pd.to_datetime(cumulative_returns.index)
spy_cumulative.index = pd.to_datetime(spy_cumulative.index)
plt.figure(figsize=(12, 6))
plt.plot(cumulative_returns.index, cumulative_returns * 100, label="Portfolio", linewidth=2)
plt.plot(spy_cumulative.index, spy_cumulative * 100, label="SPY", linewidth=2)

plt.title("Portfolio vs SPY - Cumulative Returns")
plt.xlabel("Date")
plt.ylabel("Cumulative Return (%)")
plt.legend()
plt.grid(True)
plt.axhline(y=0, color="black", linestyle="--", linewidth=1)
plt.annotate(
    f"{cumulative_returns.iloc[-1] * 100:.2f}%",
    xy=(cumulative_returns.index[-1], cumulative_returns.iloc[-1] * 100),
    xytext=(-60, -20),
    textcoords="offset points",
    color="tab:blue",
    fontsize=11,
    fontweight="bold"
)
plt.annotate(
    f"{spy_cumulative.iloc[-1] * 100:.2f}%",
    xy=(spy_cumulative.index[-1], spy_cumulative.iloc[-1] * 100),
    xytext=(-60, 15),
    textcoords="offset points",
    color="tab:orange",
    fontsize=11,
    fontweight="bold"
)
plt.savefig("cumulative_returns.png", dpi=300, bbox_inches="tight")
plt.show()

plt.figure(figsize=(10, 6))

annual_vol_pct.sort_values(ascending=False).plot(kind="bar")

plt.title("Annualized Volatility by ETF")
plt.xlabel("ETF")
plt.ylabel("Annualized Volatility (%)")
plt.grid(axis="y", alpha=0.3)
for i, value in enumerate(annual_vol_pct.sort_values(ascending=False)):
    plt.text(i, value + 0.5, f"{value:.2f}%", ha="center", fontsize=10)
plt.axhline(y=portfolio_vol * 100, color="red", linestyle="--", linewidth=2, label="Portfolio Volatility (11.92%)")
plt.legend()
plt.savefig("annual_volatility.png", dpi=300, bbox_inches="tight")
plt.show()

plt.figure(figsize=(8, 6))

plt.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)

plt.xticks(range(len(correlation.columns)), correlation.columns)
plt.yticks(range(len(correlation.index)), correlation.index)

plt.colorbar(label="Correlation")
plt.title("ETF Correlation Heatmap")
for i in range(len(correlation.index)):
    for j in range(len(correlation.columns)):
        plt.text(
            j, i,
            f"{correlation.iloc[i, j]:.2f}",
            ha="center",
            va="center",
            color="white" if abs(correlation.iloc[i, j]) > 0.7 else "black"
        )
plt.savefig("correlation_heatmap.png", dpi=300, bbox_inches="tight")
plt.show()

plt.figure(figsize=(12, 6))

plt.plot(pd.to_datetime(portfolio_drawdown.index),
         portfolio_drawdown * 100,
         label="Portfolio", linewidth=2)

plt.plot(pd.to_datetime(spy_drawdown.index),
         spy_drawdown * 100,
         label="SPY", linewidth=2)

plt.title("Portfolio vs SPY - Drawdown")
plt.xlabel("Date")
plt.ylabel("Drawdown (%)")
plt.legend()
plt.grid(True, alpha=0.3)

plt.scatter(
    pd.to_datetime(portfolio_mdd_date),
    portfolio_mdd * 100,
    color="red",
    s=70,
    zorder=5
)

plt.annotate(
    f"MDD: {portfolio_mdd * 100:.2f}%",
    xy=(pd.to_datetime(portfolio_mdd_date), portfolio_mdd * 100),
    xytext=(20, 20),
    textcoords="offset points",
    fontsize=11,
    fontweight="bold",
    color="red",
    arrowprops=dict(arrowstyle="->", color="red")
)

spy_mdd_date = spy_drawdown.idxmin()

plt.scatter(
    pd.to_datetime(spy_mdd_date),
    spy_drawdown.min() * 100,
    color="purple",
    s=70,
    zorder=5
)
plt.annotate(
    f"SPY MDD: {spy_drawdown.min() * 100:.2f}%",
    xy=(pd.to_datetime(spy_mdd_date), spy_drawdown.min() * 100),
    xytext=(25, -35),
    textcoords="offset points",
    fontsize=11,
    fontweight="bold",
    color="purple",
    arrowprops=dict(arrowstyle="->", color="purple")
)
plt.savefig("drawdown_comparison.png", dpi=300, bbox_inches="tight")
plt.show()

plt.figure(figsize=(12, 6))

plt.plot(
    pd.to_datetime(portfolio_returns.index),
    portfolio_returns * 100,
    label="Daily Portfolio Return",
    alpha=0.6
)

plt.plot(
    pd.to_datetime(rolling_var_95.index),
    rolling_var_95 * 100,
    label="95% Rolling VaR Threshold",
    color="red",
    linewidth=2
)

plt.title("Portfolio Returns vs 95% Historical VaR")
plt.xlabel("Date")
plt.ylabel("Daily Return (%)")
plt.legend()
plt.grid(True, alpha=0.3)


exception_dates = valid_exceptions[valid_exceptions].index
exception_returns = portfolio_returns.loc[exception_dates]

plt.scatter(
    pd.to_datetime(exception_dates),
    exception_returns * 100,
    color="red",
    s=25,
    label="VaR Exceptions",
    zorder=5
)

plt.legend()

plt.savefig("var_backtesting.png", dpi=300, bbox_inches="tight")

plt.show()