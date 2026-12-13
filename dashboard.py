import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import altair as alt
import exchange_calendars as xcals

from scipy.special import xlogy
from scipy.stats import chi2, norm

st.set_page_config(
    page_title="Cross-Asset Risk Dashboard",
    layout="wide"
)

# 1. 데이터 불러오기 및 계산 전 무결성 검증
# 검증에서 실패한 데이터는 위험지표 계산에 투입하지 않는다.
required_etfs = ["SPY", "QQQ", "TLT", "GLD", "USO", "UUP"]

try:
    raw_returns = pd.read_csv("etf_returns.csv", index_col=0)
except (OSError, ValueError, pd.errors.ParserError) as exc:
    st.error(f"Cannot read etf_returns.csv: {exc}")
    st.stop()

missing_etfs = sorted(set(required_etfs) - set(raw_returns.columns))
extra_etfs = sorted(set(raw_returns.columns) - set(required_etfs))
if missing_etfs or extra_etfs:
    st.error(
        f"ETF column mismatch. Missing: {missing_etfs or 'None'}; "
        f"Unexpected: {extra_etfs or 'None'}"
    )
    st.stop()

if raw_returns.columns.duplicated().any():
    st.error("Duplicated ETF column names detected.")
    st.stop()

try:
    date_index = pd.to_datetime(raw_returns.index, errors="raise")
except (TypeError, ValueError) as exc:
    st.error(f"Invalid date index in etf_returns.csv: {exc}")
    st.stop()

if date_index.hasnans or date_index.duplicated().any():
    st.error("Missing or duplicated dates in etf_returns.csv.")
    st.stop()

if not date_index.is_monotonic_increasing:
    st.error("ETF return dates must be sorted chronologically.")
    st.stop()

returns = raw_returns[required_etfs].copy()
returns.index = date_index

try:
    returns = returns.apply(pd.to_numeric, errors="raise")
except (TypeError, ValueError) as exc:
    st.error(f"Non-numeric ETF returns detected: {exc}")
    st.stop()

missing_values = int(returns.isna().sum().sum())
duplicate_dates = int(returns.index.duplicated().sum())
invalid_values = int((~np.isfinite(returns.to_numpy())).sum())

if missing_values or invalid_values:
    st.error(
        "ETF return data contains missing / NaN / infinite observations. "
        f"Missing: {missing_values}; Invalid: {invalid_values}. "
        "Correct the source CSV before running risk calculations."
    )
    st.stop()

if len(returns) <= 250:
    st.error("At least 251 daily returns are required for 250-day VaR backtesting.")
    st.stop()

data_quality_df = pd.DataFrame({
    "Check": ["Missing Values", "Duplicate Dates", "Invalid Values"],
    "Count": [missing_values, duplicate_dates, invalid_values],
})

# 2. 포트폴리오 투자 비중

# 2. 포트폴리오 기본 투자 비중
default_weights = {
    "SPY": 0.30,
    "QQQ": 0.20,
    "TLT": 0.20,
    "GLD": 0.15,
    "USO": 0.10,
    "UUP": 0.05
}

# 사이드바: ETF별 투자 비중 조절

# 최초 실행 시 기본 포트폴리오 저장
if "active_weights" not in st.session_state:
    st.session_state.active_weights = default_weights.copy()

# Each keyed slider has one source of initial values: Session State.
for etf, default_weight in default_weights.items():
    st.session_state.setdefault(f"weight_{etf}", round(default_weight * 100))

# A button callback updates widget state before the next widget run.
def reset_portfolio_weights():
    for etf, default_weight in default_weights.items():
        st.session_state[f"weight_{etf}"] = round(default_weight * 100)
    st.session_state.active_weights = default_weights.copy()

# 사이드바
with st.sidebar:
    st.header("Portfolio Settings")
    st.write("Adjust ETF portfolio weights")

    st.button("Reset to Default", width="stretch", on_click=reset_portfolio_weights)

    selected_weights = {}

    for etf, default_weight in default_weights.items():
        selected_weights[etf] = st.slider(
            f"{etf} Weight (%)",
            min_value=0,
            max_value=100,
            step=5,
            key=f"weight_{etf}"
        )

    total_weight = sum(selected_weights.values())

    st.divider()
    st.metric("Total Portfolio Weight", f"{total_weight}%")

    if total_weight == 100:
        st.success("Portfolio weights are valid.")

        if st.button("Apply Weights", width="stretch"):
            st.session_state.active_weights = {
                etf: weight / 100
                for etf, weight in selected_weights.items()
            }
            st.rerun()
    else:
        st.warning(
            f"Weights must sum to 100%. Current total: {total_weight}%"
        )

# 실제 분석에 사용되는 확정 비중
weights = st.session_state.active_weights.copy()

# 현재 적용된 비중과 수정 중인 비중 비교
allocation_status_df = pd.DataFrame({
    "ETF": list(default_weights.keys()),
    "Active (%)": [
        weights[etf] * 100
        for etf in default_weights
    ],
    "Pending (%)": [
        selected_weights[etf]
        for etf in default_weights
    ]
})

with st.sidebar:
    st.divider()
    st.subheader("Allocation Status")

    st.dataframe(
        allocation_status_df.style.format({
            "Active (%)": "{:.0f}%",
            "Pending (%)": "{:.0f}%"
        }),
        hide_index=True,
        width="stretch"
    )

    if any(
        abs(weights[etf] * 100 - selected_weights[etf]) > 1e-8
        for etf in default_weights
    ):
        st.caption("Pending changes have not been applied.")
    else:
        st.caption("All allocation changes are applied.")



# 3. 포트폴리오 위험지표 계산
# 포트폴리오 일간 수익률
portfolio_returns = returns.mul(
    pd.Series(weights).reindex(returns.columns), axis=1
).sum(axis=1, min_count=len(required_etfs))

if portfolio_returns.isna().any():
    st.error("Portfolio return calculation produced missing values.")
    st.stop()

# 포트폴리오 연율화 변동성
portfolio_vol = portfolio_returns.std() * (252 ** 0.5)
if not np.isfinite(portfolio_vol) or portfolio_vol <= 0:
    st.error("Portfolio volatility must be finite and strictly positive.")
    st.stop()

# 연율화 공분산 행렬
cov_matrix = returns.cov() * 252

# ETF 비중을 공분산 행렬 순서에 맞춤
weight_vector = pd.Series(weights).reindex(cov_matrix.columns)

# 한계위험기여도
marginal_risk = cov_matrix @ weight_vector / portfolio_vol

# 자산별 위험기여도
risk_contribution = weight_vector * marginal_risk

# 전체 위험 대비 기여 비율
risk_contribution_pct = risk_contribution / portfolio_vol * 100



risk_free_rate = 0.03
portfolio_sharpe = (portfolio_returns.mean() * 252 - risk_free_rate) / portfolio_vol

portfolio_wealth = (1 + portfolio_returns).cumprod()
portfolio_drawdown = portfolio_wealth / portfolio_wealth.cummax().clip(lower=1.0) - 1
portfolio_mdd = portfolio_drawdown.min()
var_95 = -portfolio_returns.quantile(0.05)

# 95% Historical Expected Shortfall
var_threshold_95 = portfolio_returns.quantile(0.05)

es_95 = -portfolio_returns[
    portfolio_returns <= var_threshold_95
].mean()

var_99 = -portfolio_returns.quantile(0.01)

# 99% Historical Expected Shortfall
var_threshold_99 = portfolio_returns.quantile(0.01)

es_99 = -portfolio_returns[
    portfolio_returns <= var_threshold_99
].mean()



# 4. 대시보드 제목
st.title("Cross-Asset Risk Dashboard")
st.write("ETF Portfolio Risk Monitoring System")


# STEP 7-15: Data & Model Assumptions

data_dates = pd.to_datetime(returns.index)

# STEP 7-17: Additional Data Validation

dates_sorted = returns.index.is_monotonic_increasing

numeric_columns = all(
    pd.api.types.is_numeric_dtype(returns[col])
    for col in returns.columns
)

# 절댓값 20% 초과 일간 수익률 탐지
extreme_returns = int(
    (returns.abs() > 0.20).sum().sum()
)

additional_quality_df = pd.DataFrame({
    "Check": [
        "Dates Sorted",
        "Numeric Return Columns",
        "Extreme Daily Returns (>20%)"
    ],
    "Result": [
        "Pass" if dates_sorted else "Review",
        "Pass" if numeric_columns else "Review",
        str(extreme_returns)
    ]
})

# STEP 7-18 / 7-19: 가격-수익률 일치 및 커버리지 검증
try:
    prices = pd.read_csv("etf_prices.csv", index_col=0)
    prices.index = pd.to_datetime(prices.index, errors="raise")
    prices = prices.apply(pd.to_numeric, errors="raise")
except (OSError, TypeError, ValueError, pd.errors.ParserError) as exc:
    st.error(f"Cannot validate etf_prices.csv: {exc}")
    st.stop()

price_valid = (
    not prices.empty
    and not prices.index.hasnans
    and not prices.index.duplicated().any()
    and prices.index.is_monotonic_increasing
    and np.isfinite(prices.to_numpy()).all()
    and (prices > 0).all().all()
)

if not price_valid:
    st.error("Invalid, unsorted or missing price data detected.")
    st.stop()

# Both CSVs can agree even when the same trading session is missing.
# Compare the price index to the actual XNYS exchange schedule, including
# market holidays and exceptional exchange closures.
try:
    nyse = xcals.get_calendar(
        "XNYS", start=prices.index.min(), end=prices.index.max()
    )
    expected_sessions = nyse.sessions_in_range(
        prices.index.min(), prices.index.max()
    )
except (ValueError, TypeError) as exc:
    st.error(f"Cannot validate NYSE trading sessions: {exc}")
    st.stop()

expected_sessions = expected_sessions.tz_localize(None)
missing_sessions = expected_sessions.difference(prices.index)
unexpected_sessions = prices.index.difference(expected_sessions)
if len(missing_sessions) or len(unexpected_sessions):
    def dates_preview(dates):
        return ", ".join(dates[:5].strftime("%Y-%m-%d")) + (
            ", ..." if len(dates) > 5 else ""
        )

    st.error(
        "NYSE trading-session coverage mismatch. "
        f"Missing ({len(missing_sessions)}): {dates_preview(missing_sessions) or 'None'}; "
        f"Non-session dates ({len(unexpected_sessions)}): "
        f"{dates_preview(unexpected_sessions) or 'None'}. "
        "Correct the source prices before running risk calculations."
    )
    st.stop()

recalculated_returns = prices.pct_change(fill_method=None)
expected_returns = recalculated_returns.iloc[1:]

dates_match = returns.index.equals(expected_returns.index)
etfs_match = set(returns.columns) == set(expected_returns.columns)

coverage_df = pd.DataFrame({
    "Check": ["Date Coverage Match", "ETF Coverage Match"],
    "Result": [
        "Pass" if dates_match else "Review",
        "Pass" if etfs_match else "Review",
    ],
})

# 반드시 전체 날짜/ETF가 일치한 경우에만 수익률 숫자를 비교한다.
if dates_match and etfs_match and not expected_returns.empty:
    stored_returns = returns[required_etfs]
    computed_returns = expected_returns[required_etfs]
    return_difference = (stored_returns - computed_returns).abs()
    max_return_difference = float(return_difference.to_numpy().max())
    return_match = np.isclose(
        stored_returns.to_numpy(), computed_returns.to_numpy(),
        rtol=0, atol=1e-8, equal_nan=False,
    )
    mismatch_count = int((~return_match).sum())
    compared_observations = int(return_match.size)
else:
    max_return_difference = float("nan")
    mismatch_count = -1
    compared_observations = 0

if not (dates_match and etfs_match) or mismatch_count != 0:
    st.error("Price/return coverage or values do not match. Correct the CSV files before analysis.")
    st.stop()

with st.expander("Data & Methodology", expanded=False):
    info_col1, info_col2 = st.columns(2)

    info_col1.write(
        f"**Data Period:** "
        f"{data_dates.min():%Y-%m-%d} ~ "
        f"{data_dates.max():%Y-%m-%d}"
    )

    info_col1.write("**Trading Days / Year:** 252")

    info_col2.write(
        "**Portfolio Rebalancing:** Daily"
    )

    info_col2.write(
        f"**Risk-Free Rate (Assumed):** "
        f"{risk_free_rate:.2%}"
    )

    st.caption(
        "Historical ETF returns are used for risk analysis. "
        "The portfolio assumes daily rebalancing with fixed "
        "target weights. Transaction costs, taxes, and "
        "slippage are excluded."
    )

    st.divider()
    st.markdown("**Data Quality Check**")

    st.dataframe(
        data_quality_df,
        hide_index=True,
        width="stretch"
    )

    if (
        missing_values == 0
        and duplicate_dates == 0
        and invalid_values == 0
    ):
        st.success("Data quality checks passed.")
    else:
        st.warning(
            "Data quality issues detected. "
            "Review the input dataset."
        )

    st.divider()
    st.markdown("**Additional Data Validation**")
    st.dataframe(
        additional_quality_df,
        hide_index=True,
        width="stretch"
    )

    st.divider()
    # 검증 결과
    st.subheader("Price-to-Return Consistency Check")

    check_col1, check_col2 = st.columns(2)

    check_col1.metric(
        "Maximum Return Difference",
        f"{max_return_difference:.10f}" if compared_observations else "N/A"
    )

    check_col2.metric(
        "Mismatched Observations",
        f"{mismatch_count:,}" if compared_observations else "N/A"
    )

    if compared_observations == 0:
        st.warning("No complete matching coverage; numeric comparison skipped.")
    elif mismatch_count == 0:
        st.success(
            f"Stored ETF returns match recalculated price returns "
            f"({compared_observations:,} observations compared)."
        )
    else:
        st.warning(
            f"{mismatch_count:,} of {compared_observations:,} "
            "price-derived returns did not match stored returns."
        )

    st.subheader("Dataset Coverage Validation")

    st.dataframe(
        coverage_df,
        hide_index=True,
        width="stretch"
    )

    if dates_match and etfs_match:
        st.success("Dataset coverage validation passed.")
    else:
        st.warning(
            "Dataset coverage mismatch detected."
        )


# 검정 함수: 0회/전부 예외 등 극단적 표본에서도 0으로 나누지 않는다.
def christoffersen_independence(exception_series):
    exceptions = pd.Series(exception_series).astype(int).reset_index(drop=True)
    previous = exceptions.shift(1)
    n00 = int(((previous == 0) & (exceptions == 0)).sum())
    n01 = int(((previous == 0) & (exceptions == 1)).sum())
    n10 = int(((previous == 1) & (exceptions == 0)).sum())
    n11 = int(((previous == 1) & (exceptions == 1)).sum())

    total = n00 + n01 + n10 + n11
    if total == 0 or (n00 + n01) == 0 or (n10 + n11) == 0:
        return float("nan"), float("nan")

    # Both starting states must be observed to interpret the asymptotic test.
    p01 = n01 / (n00 + n01) if (n00 + n01) else 0.0
    p11 = n11 / (n10 + n11) if (n10 + n11) else 0.0
    p = (n01 + n11) / total

    def loglike(success, failure, probability):
        return xlogy(success, probability) + xlogy(failure, 1 - probability)

    alternative_ll = loglike(n01, n00, p01) + loglike(n11, n10, p11)
    null_ll = loglike(n01 + n11, n00 + n10, p)
    lr = max(0.0, float(2 * (alternative_ll - null_ll)))
    return lr, float(chi2.sf(lr, df=1))


def test_decision(p):
    if not np.isfinite(p):
        return "N/A (Insufficient Transitions)"
    return "Fail to Reject" if p >= 0.05 else "Reject"


def combined_decision(pvalues):
    if any(np.isfinite(p) and p < 0.05 for p in pvalues):
        return "Rejected (At Least One Test)"
    if not all(np.isfinite(p) for p in pvalues):
        return "N/A (Insufficient Transitions)"
    return "Fail to Reject (All Tests)"


# Dashboard navigation
tab_overview, tab_risk, tab_validation, tab_stress, tab_simulation = st.tabs(
    ["Overview", "Risk Analytics", "Model Validation", "Stress Testing", "Simulation"]
)


with tab_overview:
    st.caption("Portfolio composition, performance, and drawdown overview.")

    # 5. 핵심 위험지표 (KPI)
    kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)

    kpi1.metric("Annualized Volatility", f"{portfolio_vol * 100:.2f}%")

    kpi2.metric("Sharpe Ratio", f"{portfolio_sharpe:.2f}")


    kpi3.metric("Maximum Drawdown", f"{portfolio_mdd * 100:.2f}%")


    kpi4.metric("95% Historical VaR (1-Day)", f"{var_95 * 100:.2f}%")


    kpi5.metric(
        "95% Historical ES (1-Day)",
        f"{es_95 * 100:.2f}%"
    )

    # 6. 수익률 데이터 확인




    # 7. 포트폴리오 투자 비중

    left_margin, content, right_margin = st.columns([2, 5, 2])

    with content:
        st.subheader("Portfolio Allocation")

        col1, col2 = st.columns(
            [1, 1],
            vertical_alignment="center",
            gap="small"
        )




    with col2:
    

        allocation_df = pd.DataFrame({
            "ETF": list(weights.keys()),
            "Weight": list(weights.values())
        })

        colors = {
            "SPY": "#527FAE",
            "QQQ": "#7396B8",
            "TLT": "#4D9D98",
            "GLD": "#8994AD",
            "USO": "#65758B",
            "UUP": "#A3B1C4"
        }

        for etf, weight in weights.items():
            st.markdown(
                f"""
                <div style="margin-bottom:16px; max-width:300px;">
                    <div style="display:flex;
                                justify-content:space-between;
                                color:#E2E8F0;
                                margin-bottom:7px;">
                        <span>{etf}</span>
                        <span>{weight:.0%}</span>
                    </div>
                    <div style="background:#344155;
                                height:8px;
                                border-radius:8px;">
                        <div style="background:{colors[etf]};
                                    width:{weight * 100}%;
                                    height:8px;
                                    border-radius:8px;">
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

    # 8. 투자 비중 원형 차트
    from io import BytesIO

    fig, ax = plt.subplots(figsize=(4, 4))

    # 차분한 다크 테마 색상
    colors = [
        "#527FAE",  # SPY
        "#7396B8",  # QQQ
        "#4D9D98",  # TLT
        "#8994AD",  # GLD
        "#65758B",  # USO
        "#A3B1C4"   # UUP
    ]

    ax.pie(
        weights.values(),
        labels=weights.keys(),
        colors=colors,
        autopct="%1.0f%%",
        startangle=90,
        wedgeprops={"width": 0.38},
        textprops={"color": "white", "fontsize": 10},
        pctdistance=0.81
    )

    ax.text(
        0, 0, "100%",
        ha="center",
        va="center",
        color="white",
        fontsize=17,
        fontweight="bold"
    )

    # 배경 투명하게 설정
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)

    # 이미지 크기를 고정해서 표시
    buffer = BytesIO()
    fig.savefig(
        buffer,
        format="png",
        transparent=True,
        bbox_inches="tight",
        dpi=150
    )




    with col1:
        st.image(buffer.getvalue(), width=330)



    plt.close(fig)


    st.subheader("Cumulative Performance")

    cumulative_returns = pd.DataFrame({
        "Portfolio": (1 + portfolio_returns).cumprod() - 1,
        "SPY": (1 + returns["SPY"]).cumprod() - 1
    })


    cumulative_returns.index = pd.to_datetime(cumulative_returns.index)




    spy_vol = returns["SPY"].std() * (252 ** 0.5)

    spy_wealth = (1 + returns["SPY"]).cumprod()
    spy_drawdown = spy_wealth / spy_wealth.cummax().clip(lower=1.0) - 1
    spy_mdd = spy_drawdown.min()

    vol_reduction = (1 - portfolio_vol / spy_vol) * 100

    perf1, perf2, perf3 = st.columns(3)

    perf1.metric(
        "Portfolio Cumulative Return",
        f"{cumulative_returns['Portfolio'].iloc[-1] * 100:.2f}%"
    )

    perf2.metric(
        "SPY Cumulative Return",
        f"{cumulative_returns['SPY'].iloc[-1] * 100:.2f}%"
    )

    perf3.metric(
        "Volatility Reduction vs SPY",
        f"{vol_reduction:.2f}%"
    )

    st.line_chart(
        cumulative_returns * 100,
        y_label="Cumulative Return (%)",
        color=["#527FAE", "#A3B1C4"]
    )


    st.subheader("Drawdown Comparison")

    mdd1, mdd2 = st.columns(2)

    mdd1.metric(
        "Portfolio Maximum Drawdown",
        f"{portfolio_mdd * 100:.2f}%"
    )

    mdd2.metric(
        "SPY Maximum Drawdown",
        f"{spy_mdd * 100:.2f}%"
    )

    drawdown_comparison = pd.DataFrame({
        "Portfolio": portfolio_drawdown * 100,
        "SPY": spy_drawdown * 100
    })

    drawdown_comparison.index = pd.to_datetime(
        drawdown_comparison.index
    )

    st.line_chart(
        drawdown_comparison,
        y_label="Drawdown (%)",
        color=["#527FAE", "#A3B1C4"]
    )


with tab_risk:
    st.caption("Asset volatility, correlations, tail risk, and risk contributions.")

    st.subheader("Asset Volatility Comparison")

    asset_volatility = returns.std() * (252 ** 0.5) * 100

    asset_volatility = asset_volatility.sort_values(
        ascending=False
    )


    vol_df = asset_volatility.reset_index()
    vol_df.columns = ["ETF", "Volatility"]

    bars = alt.Chart(vol_df).mark_bar(
        color="#527FAE"
    ).encode(
        x=alt.X(
            "Volatility:Q",
            title="Annualized Volatility (%)"
        ),
        y=alt.Y(
            "ETF:N",
            sort="-x",
            title=None
        ),
        tooltip=[
            "ETF:N",
            alt.Tooltip("Volatility:Q", format=".2f")
        ]
    )

    portfolio_line = alt.Chart(
        pd.DataFrame({
            "Portfolio Volatility": [portfolio_vol * 100]
        })
    ).mark_rule(
        color="#E5A46F",
        strokeWidth=2,
        strokeDash=[6, 4]
    ).encode(
        x="Portfolio Volatility:Q"
    )


    # 기준선 위쪽에 라벨을 표시하기 위한 별도 영역
    label_data = pd.DataFrame({
        "Portfolio Volatility": [portfolio_vol * 100],
        "Label": [f"Portfolio {portfolio_vol * 100:.2f}%"]
    })

    top_label = alt.Chart(label_data).mark_text(
        color="#E5A46F",
        align="center",
        baseline="middle",
        fontSize=13,
        fontWeight="bold"
    ).encode(
        x=alt.X(
            "Portfolio Volatility:Q",
            scale=alt.Scale(domain=[0, 40]),
            axis=None
        ),
        text="Label:N"
    ).properties(height=24)

    main_chart = (bars + portfolio_line).properties(height=180)

    combined_chart = alt.vconcat(
        top_label,
        main_chart,
        spacing=0
    ).resolve_scale(x="shared")

    st.altair_chart(
        combined_chart,
        width="stretch"
    )

    correlation_matrix = returns.corr()



    corr_df = correlation_matrix.stack().reset_index()
    corr_df.columns = ["ETF 1", "ETF 2", "Correlation"]

    heatmap = alt.Chart(corr_df).mark_rect().encode(
        x=alt.X("ETF 1:N", title=None),
        y=alt.Y("ETF 2:N", title=None),
        color=alt.Color(
            "Correlation:Q",
            scale=alt.Scale(
                domain=[-1, 0, 1],
                range=["#4D9D98", "#263445", "#527FAE"]
            ),
            title="Correlation"
        ),
        tooltip=[
            "ETF 1:N",
            "ETF 2:N",
            alt.Tooltip("Correlation:Q", format=".2f")
        ]


    ).properties(
        width=600,
        height=400
    )

    left_space, center_area, right_space = st.columns([1.2, 2, 0.8])

    with center_area:
        st.subheader("Asset Correlation Heatmap")

        # 히트맵 각 칸에 상관계수 표시
        heatmap_text = alt.Chart(corr_df).mark_text(
            color="white",
            fontSize=14,
            fontWeight="bold"
        ).encode(
            x=alt.X("ETF 1:N", title=None),
            y=alt.Y("ETF 2:N", title=None),
            text=alt.Text("Correlation:Q", format=".2f")
        )

        st.altair_chart(
            (heatmap + heatmap_text).properties(
                width=600,
                height=500
            ),
            width="content"
        )

    st.divider()

    st.subheader("Historical VaR & Expected Shortfall")

    tail_risk_df = pd.DataFrame({
        "Confidence Level": ["95%", "99%"],
        "VaR (1-Day)": [
            f"{var_95 * 100:.2f}%",
            f"{var_99 * 100:.2f}%"
        ],
        "Expected Shortfall (1-Day)": [
            f"{es_95 * 100:.2f}%",
            f"{es_99 * 100:.2f}%"
        ]
    })

    st.dataframe(
        tail_risk_df,
        hide_index=True,
        width="stretch"
    )


    st.subheader("Portfolio Risk Contribution")

    risk_df = risk_contribution_pct.reset_index()
    risk_df.columns = ["ETF", "Risk Contribution (%)"]

    risk_chart = alt.Chart(risk_df).mark_bar(
        color="#527FAE"
    ).encode(
        x=alt.X(
            "Risk Contribution (%):Q",
            title="Risk Contribution (%)"
        ),
        y=alt.Y(
            "ETF:N",
            sort="-x",
            title=None
        ),
        tooltip=[
            "ETF:N",
            alt.Tooltip("Risk Contribution (%):Q", format=".2f")
        ]
    ).properties(height=250)

    st.altair_chart(
        risk_chart,
        width="stretch"
    )

    st.markdown("#### Allocation vs Risk Contribution")

    allocation_risk_df = pd.DataFrame({
        "ETF": weight_vector.index,
        "Portfolio Weight (%)": weight_vector.values * 100,
        "Risk Contribution (%)": risk_contribution_pct.values
    })

    st.dataframe(
        allocation_risk_df.style.format({
            "Portfolio Weight (%)": "{:.2f}%",
            "Risk Contribution (%)": "{:.2f}%"
        }),
        hide_index=True,
        width="stretch"
    )

    # 위험기여도 합계 검증
    total_risk_contribution = risk_contribution_pct.sum()

    st.metric(
        "Total Risk Contribution",
        f"{total_risk_contribution:.2f}%"
    )

    # 위험기여도가 가장 높은 ETF
    highest_risk_etf = risk_contribution_pct.idxmax()
    highest_risk_value = risk_contribution_pct.max()

    st.metric(
        "Largest Risk Contributor",
        f"{highest_risk_etf} ({highest_risk_value:.2f}%)"
    )

    # ETF별 투자 비중 대비 위험기여도 차이
    risk_weight_gap = (
        risk_contribution_pct - weight_vector * 100
    )

    risk_weight_gap = risk_weight_gap.sort_values(
        ascending=False
    )

    st.subheader("Risk Contribution vs Portfolio Weight")

    gap_df = risk_weight_gap.reset_index()
    gap_df.columns = ["ETF", "Risk Gap (%p)"]

    gap_chart = alt.Chart(gap_df).mark_bar().encode(
        x=alt.X(
            "Risk Gap (%p):Q",
            title="Risk Contribution − Portfolio Weight (%p)"
        ),
        y=alt.Y(
            "ETF:N",
            sort="-x",
            title=None
        ),
        color=alt.condition(
            alt.datum["Risk Gap (%p)"] >= 0,
            alt.value("#527FAE"),
            alt.value("#4D9D98")
        ),
        tooltip=[
            "ETF:N",
            alt.Tooltip("Risk Gap (%p):Q", format=".2f")
        ]
    ).properties(height=250)

    st.altair_chart(
        gap_chart,
        width="stretch"
    )


    # Risk Contribution Validation — within Risk Analytics tab
    # STEP 7-21: Risk Contribution Validation

    # ETF별 절대 위험기여도 합계
    total_absolute_rc = risk_contribution.sum()

    # 포트폴리오 변동성과 비교
    rc_difference = abs(
        total_absolute_rc - portfolio_vol
    )

    # 위험기여도 비율 합계
    total_percentage_rc = risk_contribution_pct.sum()

    st.subheader("Risk Contribution Validation")

    rc_col1, rc_col2, rc_col3 = st.columns(3)

    rc_col1.metric(
        "Portfolio Volatility",
        f"{portfolio_vol * 100:.4f}%"
    )

    rc_col2.metric(
        "Sum of Risk Contributions",
        f"{total_absolute_rc * 100:.4f}%"
    )

    rc_col3.metric(
        "Total Risk Contribution (%)",
        f"{total_percentage_rc:.4f}%"
    )

    if (
        rc_difference < 1e-8
        and abs(total_percentage_rc - 100) < 1e-6
    ):
        st.success(
            "Risk contributions reconcile with portfolio volatility."
        )
    else:
        st.warning(
            "Risk contribution reconciliation failed."
        )


with tab_validation:
    st.caption("Rolling historical VaR backtesting and statistical validation.")

    rolling_var_95 = (
        portfolio_returns
        .rolling(window=250)
        .quantile(0.05)
        .shift(1)
    )

    st.subheader("VaR Backtesting")

    backtest_df = pd.DataFrame({
        "Return": portfolio_returns,
        "VaR Threshold": rolling_var_95
    }).dropna()

    backtest_df.index = pd.to_datetime(backtest_df.index)

    backtest_df["Exception"] = (
        backtest_df["Return"] < backtest_df["VaR Threshold"]
    )

    backtest_df = backtest_df.reset_index()
    backtest_df = backtest_df.rename(
        columns={backtest_df.columns[0]: "Date"}
    )

    exception_count = backtest_df["Exception"].sum()
    observation_count = len(backtest_df)
    exception_rate = exception_count / observation_count * 100

    christoffersen_lr, christoffersen_pvalue = christoffersen_independence(
        backtest_df["Exception"]
    )

    expected_exception_rate = 0.05

    observed_exception_rate = exception_count / observation_count

    kupiec_n = observation_count


    kupiec_lr = 2 * (
        xlogy(
            exception_count,
            observed_exception_rate / expected_exception_rate
        )
        + xlogy(
            kupiec_n - exception_count,
            (1 - observed_exception_rate) / (1 - expected_exception_rate)
        )
    )

    kupiec_pvalue = chi2.sf(kupiec_lr, df=1)
    # Christoffersen Conditional Coverage Test
    conditional_coverage_lr = kupiec_lr + christoffersen_lr

    conditional_coverage_pvalue = chi2.sf(
        conditional_coverage_lr,
        df=2
    )
    var1, var2, var3 = st.columns(3)

    var1.metric(
        "Backtesting Observations",
        f"{observation_count:,}"
    )

    var2.metric(
        "VaR Exceptions",
        f"{exception_count:,}"
    )

    var3.metric(
        "Exception Rate",
        f"{exception_rate:.2f}%"
    )

    returns_line = alt.Chart(backtest_df).mark_line(
        color="#527FAE",
        opacity=0.6
    ).encode(
        x=alt.X("Date:T", title=None),
        y=alt.Y("Return:Q", title="Daily Return"),
        tooltip=["Date:T", alt.Tooltip("Return:Q", format=".2%")]
    )

    var_line = alt.Chart(backtest_df).mark_line(
        color="#E5A46F",
        strokeDash=[6, 4],
        strokeWidth=2
    ).encode(
        x="Date:T",
        y="VaR Threshold:Q"
    )

    exceptions = alt.Chart(
        backtest_df[backtest_df["Exception"]]
    ).mark_circle(
        color="#E57373",
        size=45
    ).encode(
        x="Date:T",
        y="Return:Q"
    )

    st.altair_chart(
        returns_line + var_line + exceptions,
        width="stretch"
    )

    # VaR 검정 결과 요약
    st.markdown("#### Historical VaR Validation — Detail")

    validation_df = pd.DataFrame({
        "Test": [
            "Kupiec POF",
            "Christoffersen Independence",
            "Conditional Coverage"
        ],
        "LR Statistic": [
            kupiec_lr,
            christoffersen_lr,
            conditional_coverage_lr
        ],
        "p-value": [
            kupiec_pvalue,
            christoffersen_pvalue,
            conditional_coverage_pvalue
        ]
    })

    validation_df["Decision (5%)"] = validation_df["p-value"].apply(
        test_decision
    )

    st.dataframe(
        validation_df,
        hide_index=True,
        width="stretch"
    )
    with st.expander("Kupiec POF Test — Details"):
        kupiec_col1, kupiec_col2 = st.columns(2)

        kupiec_col1.metric(
            "Kupiec LR Statistic",
            f"{kupiec_lr:.4f}"
        )

        kupiec_col2.metric(
            "Kupiec p-value",
            f"{kupiec_pvalue:.4f}"
        )

        if kupiec_pvalue >= 0.05:
            st.success(
                "Fail to reject H₀: Exception frequency is consistent "
                "with the expected 5% rate at the 5% significance level."
            )
        else:
            st.error(
                "Reject H₀: Exception frequency differs significantly "
                "from the expected 5% rate."
            )


    with st.expander("Christoffersen Independence Test — Details"):
        ind_col1, ind_col2 = st.columns(2)

        ind_col1.metric(
            "Independence LR Statistic",
            f"{christoffersen_lr:.4f}"
        )

        ind_col2.metric(
            "Independence p-value",
            f"{christoffersen_pvalue:.4f}"
        )

        if not np.isfinite(christoffersen_pvalue):
            st.info("N/A: insufficient transitions for this test.")
        elif christoffersen_pvalue >= 0.05:
            st.info(
                "Fail to reject H₀: No statistically significant "
                "dependence between consecutive VaR exceptions "
                "at the 5% significance level."
            )
        else:
            st.warning(
                "Reject H₀: Evidence of dependence between "
                "consecutive VaR exceptions."
            )



    with st.expander("Christoffersen Conditional Coverage Test — Details"):
        cc_col1, cc_col2 = st.columns(2)

        cc_col1.metric(
            "Conditional Coverage LR Statistic",
            f"{conditional_coverage_lr:.4f}"
        )

        cc_col2.metric(
            "Conditional Coverage p-value",
            f"{conditional_coverage_pvalue:.4f}"
        )

        if not np.isfinite(conditional_coverage_pvalue):
            st.info("N/A: insufficient transitions for this test.")
        elif conditional_coverage_pvalue >= 0.05:
            st.info(
                "Fail to reject H₀: No statistically significant "
                "evidence of incorrect VaR coverage at the "
                "5% significance level."
            )
        else:
            st.warning(
                "Reject H₀: Evidence of incorrect VaR coverage "
                "at the 5% significance level."
            )

    st.divider()
    st.header("Historical vs EWMA VaR Models")
    st.caption("Side-by-side model risk forecasts, backtesting, and exception analysis.")

    # STEP 7-3: EWMA Parametric VaR
    ewma_lambda = 0.94
    initial_window = 250

    # 초기 250거래일로 EWMA 분산의 시작값 추정
    ewma_variance = pd.Series(
        float("nan"),
        index=portfolio_returns.index,
        dtype=float
    )

    ewma_variance.iloc[initial_window] = (
        portfolio_returns.iloc[:initial_window].var()
    )

    # 미래 데이터를 사용하지 않는 1일 선행 변동성 추정
    for i in range(initial_window + 1, len(portfolio_returns)):
        previous_return = portfolio_returns.iloc[i - 1]

        ewma_variance.iloc[i] = (
            ewma_lambda * ewma_variance.iloc[i - 1]
            + (1 - ewma_lambda) * previous_return ** 2
        )

    ewma_volatility = ewma_variance.pow(0.5)

    # 일간 평균수익률 0, 정규분포 가정
    z_95 = norm.ppf(0.95)
    ewma_var_95 = z_95 * ewma_volatility

    # 기존 Historical VaR와 비교
    ewma_comparison = pd.DataFrame({
        "Historical VaR": -rolling_var_95 * 100,
        "EWMA VaR": ewma_var_95 * 100
    }).dropna()

    ewma_comparison.index = pd.to_datetime(
        ewma_comparison.index
    )

    st.subheader("Historical vs EWMA VaR")

    st.line_chart(
        ewma_comparison,
        y_label="1-Day 95% VaR (%)",
        color=["#527FAE", "#E5A46F"]
    )

    # STEP 7-4: Historical vs EWMA VaR Backtesting

    # 동일한 날짜를 기준으로 두 모델 비교
    model_backtest_df = pd.DataFrame({
        "Return": portfolio_returns,
        "Historical VaR": -rolling_var_95,
        "EWMA VaR": ewma_var_95
    }).dropna()

    # 실제 손실이 VaR를 초과했는지 확인
    model_backtest_df["Historical Exception"] = (
        model_backtest_df["Return"]
        < -model_backtest_df["Historical VaR"]
    )

    model_backtest_df["EWMA Exception"] = (
        model_backtest_df["Return"]
        < -model_backtest_df["EWMA VaR"]
    )

    # 백테스팅 관측치 수
    model_observations = len(model_backtest_df)

    # 모델별 VaR 초과 횟수
    historical_exceptions = int(
        model_backtest_df["Historical Exception"].sum()
    )

    ewma_exceptions = int(
        model_backtest_df["EWMA Exception"].sum()
    )

    # 모델별 초과 비율
    historical_exception_rate = (
        historical_exceptions / model_observations * 100
    )

    ewma_exception_rate = (
        ewma_exceptions / model_observations * 100
    )

    # 비교표
    model_validation_df = pd.DataFrame({
        "Model": ["Historical VaR", "EWMA VaR"],
        "Observations": [
            model_observations,
            model_observations
        ],
        "Exceptions": [
            historical_exceptions,
            ewma_exceptions
        ],
        "Exception Rate (%)": [
            historical_exception_rate,
            ewma_exception_rate
        ],
        "Expected Rate (%)": [5.0, 5.0]
    })

    st.subheader("VaR Model Backtesting Comparison")

    st.dataframe(
        model_validation_df.style.format({
            "Exception Rate (%)": "{:.2f}%",
            "Expected Rate (%)": "{:.2f}%"
        }),
        hide_index=True,
        width="stretch"
    )

    # STEP 7-5: Kupiec POF Test Comparison
    expected_rate = 0.05

    def kupiec_test(exceptions, observations, expected=0.05):
        observed = exceptions / observations

        lr_stat = 2 * (
            xlogy(exceptions, observed / expected)
            + xlogy(
                observations - exceptions,
                (1 - observed) / (1 - expected)
            )
        )

        p_value = chi2.sf(lr_stat, df=1)

        return lr_stat, p_value


    historical_lr, historical_p = kupiec_test(
        historical_exceptions,
        model_observations
    )

    ewma_lr, ewma_p = kupiec_test(
        ewma_exceptions,
        model_observations
    )

    kupiec_comparison_df = pd.DataFrame({
        "Model": ["Historical VaR", "EWMA VaR"],
        "Kupiec LR": [historical_lr, ewma_lr],
        "p-value": [historical_p, ewma_p]
    })

    kupiec_comparison_df["Decision (5%)"] = (
        kupiec_comparison_df["p-value"].apply(
            test_decision
        )
    )

    st.subheader("Kupiec POF Test — Model Comparison")

    st.dataframe(
        kupiec_comparison_df.style.format({
            "Kupiec LR": "{:.4f}",
            "p-value": "{:.4f}"
        }),
        hide_index=True,
        width="stretch"
    )

    # STEP 7-6: Christoffersen Independence Test Comparison

    historical_ind_lr, historical_ind_p = christoffersen_independence(
        model_backtest_df["Historical Exception"]
    )

    ewma_ind_lr, ewma_ind_p = christoffersen_independence(
        model_backtest_df["EWMA Exception"]
    )

    independence_comparison_df = pd.DataFrame({
        "Model": ["Historical VaR", "EWMA VaR"],
        "Independence LR": [
            historical_ind_lr,
            ewma_ind_lr
        ],
        "p-value": [
            historical_ind_p,
            ewma_ind_p
        ]
    })

    independence_comparison_df["Decision (5%)"] = (
        independence_comparison_df["p-value"].apply(
            test_decision
        )
    )

    st.subheader("Christoffersen Independence Test — Model Comparison")

    st.dataframe(
        independence_comparison_df.style.format({
            "Independence LR": "{:.4f}",
            "p-value": "{:.4f}"
        }),
        hide_index=True,
        width="stretch"
    )

    # Conditional Coverage Test
    # Kupiec + Independence 검정통계량 결합

    historical_cc_lr = historical_lr + historical_ind_lr
    historical_cc_p = chi2.sf(historical_cc_lr, df=2)

    ewma_cc_lr = ewma_lr + ewma_ind_lr
    ewma_cc_p = chi2.sf(ewma_cc_lr, df=2)

    # STEP 7-8: VaR Model Validation Summary

    validation_summary_df = pd.DataFrame({
        "Model": [
            "Historical VaR",
            "EWMA VaR"
        ],
        "Exceptions": [
            historical_exceptions,
            ewma_exceptions
        ],
        "Exception Rate (%)": [
            historical_exception_rate,
            ewma_exception_rate
        ],
        "Kupiec p-value": [
            historical_p,
            ewma_p
        ],
        "Independence p-value": [
            historical_ind_p,
            ewma_ind_p
        ],
        "Conditional Coverage p-value": [
            historical_cc_p,
            ewma_cc_p
        ]
    })

    # 세 검정을 모두 통과했는지 판정
    validation_summary_df["Validation Result"] = (
        validation_summary_df.apply(
            lambda row: combined_decision([
                row["Kupiec p-value"], row["Independence p-value"],
                row["Conditional Coverage p-value"]
            ]),
            axis=1
        )
    )

    st.subheader("VaR Model Validation Summary")

    st.dataframe(
        validation_summary_df.style.format({
            "Exception Rate (%)": "{:.2f}%",
            "Kupiec p-value": "{:.4f}",
            "Independence p-value": "{:.4f}",
            "Conditional Coverage p-value": "{:.4f}"
        }),
        hide_index=True,
        width="stretch"
    )

    # STEP 7-9: VaR Model Behavior Comparison

    # 모델별 평균 VaR
    historical_avg_var = (
        model_backtest_df["Historical VaR"].mean() * 100
    )

    ewma_avg_var = (
        model_backtest_df["EWMA VaR"].mean() * 100
    )

    # 두 모델에서 예외가 발생한 날짜 비교
    historical_dates = set(
        model_backtest_df.index[
            model_backtest_df["Historical Exception"]
        ]
    )

    ewma_dates = set(
        model_backtest_df.index[
            model_backtest_df["EWMA Exception"]
        ]
    )

    common_exceptions = len(historical_dates & ewma_dates)
    historical_only = len(historical_dates - ewma_dates)
    ewma_only = len(ewma_dates - historical_dates)

    st.subheader("VaR Model Behavior Comparison")

    behavior_col1, behavior_col2 = st.columns(2)

    behavior_col1.metric(
        "Average Historical VaR",
        f"{historical_avg_var:.2f}%"
    )

    behavior_col2.metric(
        "Average EWMA VaR",
        f"{ewma_avg_var:.2f}%"
    )

    exception_comparison_df = pd.DataFrame({
        "Category": [
            "Common Exceptions",
            "Historical Only",
            "EWMA Only"
        ],
        "Count": [
            common_exceptions,
            historical_only,
            ewma_only
        ]
    })

    st.dataframe(
        exception_comparison_df,
        hide_index=True,
        width="stretch"
    )

    # STEP 7-10: VaR Exception Date Analysis

    exception_detail_df = model_backtest_df[
        model_backtest_df["Historical Exception"]
        | model_backtest_df["EWMA Exception"]
    ].copy()

    # 예외 발생 유형 구분
    def classify_exception(row):
        if row["Historical Exception"] and row["EWMA Exception"]:
            return "Both Models"
        elif row["Historical Exception"]:
            return "Historical Only"
        else:
            return "EWMA Only"

    exception_detail_df["Exception Type"] = (
        exception_detail_df.apply(classify_exception, axis=1)
    )

    # 날짜와 수익률을 보기 편하게 정리
    exception_detail_df.index = pd.to_datetime(
        exception_detail_df.index
    )

    exception_detail_df.index.name = "Date"

    exception_detail_df = exception_detail_df[
        ["Return", "Historical VaR", "EWMA VaR", "Exception Type"]
    ].copy()

    exception_detail_df[
        ["Return", "Historical VaR", "EWMA VaR"]
    ] *= 100

    st.subheader("VaR Exception Date Analysis")

    exception_filter = st.selectbox(
        "Select Exception Type",
        ["All", "Historical Only", "EWMA Only", "Both Models"]
    )

    if exception_filter == "All":
        filtered_exceptions = exception_detail_df
    else:
        filtered_exceptions = exception_detail_df[
            exception_detail_df["Exception Type"] == exception_filter
        ]

    st.dataframe(
        filtered_exceptions.sort_index(ascending=False).style.format({
            "Return": "{:+.2f}%",
            "Historical VaR": "{:.2f}%",
            "EWMA VaR": "{:.2f}%"
        }),
        width="stretch"
    )


# Fixed NYSE scenario dates; 2025-04-18 (Good Friday) is not a session.
stress_required_dates = pd.to_datetime([
    '2025-03-24',
    '2025-03-25',
    '2025-03-26',
    '2025-03-27',
    '2025-03-28',
    '2025-03-31',
    '2025-04-01',
    '2025-04-02',
    '2025-04-03',
    '2025-04-04',
    '2025-04-07',
    '2025-04-08',
    '2025-04-09',
    '2025-04-10',
    '2025-04-11',
    '2025-04-14',
    '2025-04-15',
    '2025-04-16',
    '2025-04-17',
    '2025-04-21',
    '2025-04-22',
    '2025-04-23',
    '2025-04-24',
    '2025-04-25',
    '2025-04-28',
    '2025-04-29',
    '2025-04-30',
])
stress_available = stress_required_dates.isin(model_backtest_df.index).all()

with tab_stress:
    if not stress_available:
        st.warning("Tariff scenario unavailable: complete event dates and VaR history are required.")
    else:
        st.caption("Historical tariff-shock scenario analysis and exact return attribution.")

        # Stress Testing: 2025 Tariff Shock
        st.subheader("Historical Stress Testing")

        stress_start = "2025-04-02"
        stress_end = "2025-04-09"

        stress_returns = portfolio_returns.loc[
            stress_start:stress_end
        ]

        # 관세 충격 기간의 SPY 수익률
        stress_spy_returns = returns["SPY"].loc[
            stress_start:stress_end
        ]

        # 해당 기간 누적수익률 계산
        stress_portfolio_return = (1 + stress_returns).prod() - 1
        stress_spy_return = (1 + stress_spy_returns).prod() - 1

        # 결과 표시
        stress_col1, stress_col2 = st.columns(2)

        stress_col1.metric(
            "Portfolio Return — Tariff Shock",
            f"{stress_portfolio_return * 100:.2f}%"
        )

        stress_col2.metric(
            "SPY Return — Tariff Shock",
            f"{stress_spy_return * 100:.2f}%"
        )

        # 관세 충격 기간 누적수익률
        stress_cumulative = pd.DataFrame({
            "Portfolio": (1 + stress_returns).cumprod() - 1,
            "SPY": (1 + stress_spy_returns).cumprod() - 1
        })

        stress_cumulative.index = pd.to_datetime(
            stress_cumulative.index
        )


        stress_chart_df = (stress_cumulative * 100).copy()

        stress_chart_df.index = stress_chart_df.index.strftime("%m/%d")

        stress_chart_df.index.name = "Trading Date"

        st.line_chart(
            stress_chart_df,
            x_label="Trading Date",
            y_label="Cumulative Return (%)",
            color=["#527FAE", "#A3B1C4"]
        )

        # 관세 충격 급락 구간: 2025-04-03 ~ 2025-04-08
        crash_start = "2025-04-03"
        crash_end = "2025-04-08"

        crash_portfolio = (
            (1 + portfolio_returns.loc[crash_start:crash_end]).prod() - 1
        )

        crash_spy = (
            (1 + returns["SPY"].loc[crash_start:crash_end]).prod() - 1
        )

        crash_col1, crash_col2 = st.columns(2)

        crash_col1.metric(
            "Portfolio Return — Crash Period",
            f"{crash_portfolio * 100:.2f}%"
        )

        crash_col2.metric(
            "SPY Return — Crash Period",
            f"{crash_spy * 100:.2f}%"
        )

        # 관세 유예 발표일: 2025-04-09
        rebound_date = "2025-04-09"

        rebound_portfolio = portfolio_returns.loc[rebound_date]
        rebound_spy = returns["SPY"].loc[rebound_date]

        rebound_col1, rebound_col2 = st.columns(2)

        rebound_col1.metric(
            "Portfolio Return — Rebound Day",
            f"{rebound_portfolio * 100:.2f}%"
        )

        rebound_col2.metric(
            "SPY Return — Rebound Day",
            f"{rebound_spy * 100:.2f}%"
        )

        st.markdown("#### Stress Test Summary")

        stress_summary = pd.DataFrame({
            "Scenario": [
                "Market Crash (Apr 3–8)",
                "Rebound (Apr 9)",
                "Full Event (Apr 2–9)"
            ],
            "Portfolio (%)": [
                crash_portfolio * 100,
                rebound_portfolio * 100,
                stress_portfolio_return * 100
            ],
            "SPY (%)": [
                crash_spy * 100,
                rebound_spy * 100,
                stress_spy_return * 100
            ]
        })

        stress_summary["Difference (%p)"] = (
            stress_summary["Portfolio (%)"] - stress_summary["SPY (%)"]
        )

        st.dataframe(
            stress_summary.style.format({
                "Portfolio (%)": "{:+.2f}%",
                "SPY (%)": "{:+.2f}%",
                "Difference (%p)": "{:+.2f}"
            }),
            hide_index=True,
            width="stretch"
        )

        # 관세 충격 급락 기간의 ETF별 일간 수익률
        crash_daily_returns = returns.loc[
            crash_start:crash_end
        ]

        # 해당 기간의 포트폴리오 일간 수익률
        crash_daily_portfolio = portfolio_returns.loc[
            crash_start:crash_end
        ]

        # 각 거래일 시작 시점까지 누적된 포트폴리오 가치
        wealth_before_day = (
            (1 + crash_daily_portfolio).cumprod()
            .shift(1, fill_value=1.0)
        )

        # 일별 ETF 기여도를 누적수익률 기준으로 환산
        exact_contribution = (
            crash_daily_returns
            .mul(pd.Series(weights), axis=1)
            .mul(wealth_before_day, axis=0)
            .sum(axis=0)
            * 100
        )

        # 기여도 합계 검증
        contribution_total = exact_contribution.sum()

        st.subheader("Stress Test — Asset Contribution")

        contribution_df = exact_contribution.reset_index()

        contribution_df.columns = ["ETF", "Contribution (%p)"]

        contribution_chart = alt.Chart(contribution_df).mark_bar().encode(
            x=alt.X(
                "Contribution (%p):Q",
                title="Return Contribution (%p)"
            ),
            y=alt.Y(
                "ETF:N",
                sort="-x",
                title=None
            ),
            color=alt.condition(
                alt.datum["Contribution (%p)"] >= 0,
                alt.value("#4D9D98"),
                alt.value("#E57373")
            ),
            tooltip=[
                "ETF:N",
                alt.Tooltip("Contribution (%p):Q", format=".2f")
            ]
        ).properties(height=260)

        st.altair_chart(
            contribution_chart,
            width="stretch"
        )



        # 정확한 손익 기여도 합계 검증
        contribution_difference = (
            contribution_total - crash_portfolio * 100
        )

        check_col1, check_col2 = st.columns(2)

        check_col1.metric(
            "Total Asset Contribution",
            f"{contribution_total:.2f}%"
        )

        check_col2.metric(
            "Portfolio Crash Return",
            f"{crash_portfolio * 100:.2f}%"
        )

        if abs(contribution_difference) < 1e-8:
            st.success("Asset contributions reconcile with portfolio return.")
        else:
            st.warning(
                f"Contribution difference: {contribution_difference:.6f}%p"
            )

        st.divider()
        st.header("Tariff Shock — VaR Dynamics")
        st.caption("Comparison of pre-shock, shock, and post-shock VaR model behavior.")

        # STEP 7-11: Tariff Shock VaR Response Analysis

        # 날짜 인덱스 통일
        tariff_var_df = model_backtest_df.copy()
        tariff_var_df.index = pd.to_datetime(tariff_var_df.index)

        # 분석 구간 설정
        tariff_periods = {
            "Pre-Shock": ("2025-03-24", "2025-04-02"),
            "Shock & Rebound": ("2025-04-03", "2025-04-09"),
            "Post-Shock": ("2025-04-10", "2025-04-30")
        }

        tariff_results = []

        for period_name, (start, end) in tariff_periods.items():
            period_data = tariff_var_df.loc[start:end]

            tariff_results.append({
                "Period": period_name,
                "Trading Days": len(period_data),
                "Historical VaR (%)": (
                    period_data["Historical VaR"].mean() * 100
                ),
                "EWMA VaR (%)": (
                    period_data["EWMA VaR"].mean() * 100
                ),
                "Historical Exceptions": int(
                    period_data["Historical Exception"].sum()
                ),
                "EWMA Exceptions": int(
                    period_data["EWMA Exception"].sum()
                )
            })

        tariff_results_df = pd.DataFrame(tariff_results)

        tariff_results_df["EWMA − Historical (%p)"] = (
            tariff_results_df["EWMA VaR (%)"]
            - tariff_results_df["Historical VaR (%)"]
        )

        st.subheader("Tariff Shock — VaR Model Response")

        st.dataframe(
            tariff_results_df.style.format({
                "Historical VaR (%)": "{:.2f}%",
                "EWMA VaR (%)": "{:.2f}%",
                "EWMA − Historical (%p)": "{:+.2f}"
            }),
            hide_index=True,
            width="stretch"
        )

        # STEP 7-12: VaR Response Magnitude

        # 충격 전후 평균 VaR 추출
        pre_shock = tariff_results_df.loc[
            tariff_results_df["Period"] == "Pre-Shock"
        ].iloc[0]

        post_shock = tariff_results_df.loc[
            tariff_results_df["Period"] == "Post-Shock"
        ].iloc[0]

        # 모델별 VaR 변화율
        historical_var_change = (
            post_shock["Historical VaR (%)"]
            / pre_shock["Historical VaR (%)"] - 1
        ) * 100

        ewma_var_change = (
            post_shock["EWMA VaR (%)"]
            / pre_shock["EWMA VaR (%)"] - 1
        ) * 100

with tab_simulation:
    st.caption("Compare baseline and active allocations across risk and performance.")

    # 기본 포트폴리오의 일간 수익률
    baseline_returns = returns.mul(
        pd.Series(default_weights)
    ).sum(axis=1)

    # 기본 포트폴리오 위험지표
    baseline_vol = baseline_returns.std() * (252 ** 0.5)

    baseline_var = -baseline_returns.quantile(0.05)

    baseline_es = -baseline_returns[
        baseline_returns <= baseline_returns.quantile(0.05)
    ].mean()

    # 기본 포트폴리오 vs 변경 포트폴리오
    comparison_df = pd.DataFrame({
        "Risk Metric": [
            "Annualized Volatility",
            "95% Historical VaR",
            "95% Historical ES"
        ],
        "Baseline (%)": [
            baseline_vol * 100,
            baseline_var * 100,
            baseline_es * 100
        ],
        "Adjusted (%)": [
            portfolio_vol * 100,
            var_95 * 100,
            es_95 * 100
        ]
    })

    comparison_df["Change (%p)"] = (
        comparison_df["Adjusted (%)"]
        - comparison_df["Baseline (%)"]
    )


    st.subheader("Portfolio Risk Comparison")

    st.dataframe(
        comparison_df.style.format({
            "Baseline (%)": "{:.2f}%",
            "Adjusted (%)": "{:.2f}%",
            "Change (%p)": "{:+.2f}"
        }),
        hide_index=True,
        width="stretch"
    )

    # 비교표를 그래프용 데이터로 변환
    comparison_chart_df = comparison_df.melt(
        id_vars="Risk Metric",
        value_vars=["Baseline (%)", "Adjusted (%)"],
        var_name="Portfolio",
        value_name="Risk (%)"
    )


    # 지표별 독립적인 비교 그래프
    metric_order = [
        "Annualized Volatility",
        "95% Historical VaR",
        "95% Historical ES"
    ]

    metric_labels = [
        "Annualized Volatility (%)",
        "95% Historical VaR (%)",
        "95% Historical ES (%)"
    ]

    chart_cols = st.columns(3)

    for col, metric, label in zip(
        chart_cols, metric_order, metric_labels
    ):
        metric_data = comparison_chart_df[
            comparison_chart_df["Risk Metric"] == metric
        ]

        chart = alt.Chart(metric_data).mark_bar(
            size=65
        ).encode(
            x=alt.X(
                "Portfolio:N",
                sort=["Baseline (%)", "Adjusted (%)"],
                title=None,
                axis=alt.Axis(labelAngle=0)
            ),
            y=alt.Y(
                "Risk (%):Q",
                title=None,
                scale=alt.Scale(zero=True)
            ),
            color=alt.Color(
                "Portfolio:N",
                scale=alt.Scale(
                    domain=["Baseline (%)", "Adjusted (%)"],
                    range=["#A3B1C4", "#527FAE"]
                ),
                legend=None
            ),
            tooltip=[
                "Portfolio:N",
                alt.Tooltip("Risk (%):Q", format=".2f")
            ]
        ).properties(
            title=label,
            height=260
        )

        with col:
            st.altair_chart(
                chart,
                width="stretch"
            )


    # 기본 포트폴리오 대비 위험 변화율 계산
    vol_change_pct = (
        (portfolio_vol / baseline_vol) - 1
    ) * 100

    var_change_pct = (
        (var_95 / baseline_var) - 1
    ) * 100

    es_change_pct = (
        (es_95 / baseline_es) - 1
    ) * 100

    st.subheader("Risk Change Analysis")

    st.write(
        f"Annualized volatility changed by "
        f"{vol_change_pct:+.2f}% relative to baseline."
    )

    st.write(
        f"95% Historical VaR changed by "
        f"{var_change_pct:+.2f}% relative to baseline."
    )

    st.write(
        f"95% Historical ES changed by "
        f"{es_change_pct:+.2f}% relative to baseline."
    )


    # 위험지표 변화 상태 판정
    tolerance = 1e-8

    if all(
        abs(change) < tolerance
        for change in [vol_change_pct, var_change_pct, es_change_pct]
    ):
        st.info(
            "Portfolio risk is unchanged compared with the baseline."
        )

    elif all(
        change < -tolerance
        for change in [vol_change_pct, var_change_pct, es_change_pct]
    ):
        st.success(
            "All three risk metrics decreased "
            "compared with the baseline portfolio."
        )

    elif all(
        change > tolerance
        for change in [vol_change_pct, var_change_pct, es_change_pct]
    ):
        st.warning(
            "All three risk metrics increased "
            "compared with the baseline portfolio."
        )

    else:
        st.info(
            "Risk metrics show mixed or partially unchanged results "
            "compared with the baseline portfolio."
        )


    # 기본 포트폴리오와 변경 포트폴리오의 연율화 수익률 비교
    baseline_annual_return = (
        (1 + baseline_returns).prod() ** (252 / len(baseline_returns)) - 1
    )

    adjusted_annual_return = (
        (1 + portfolio_returns).prod() ** (252 / len(portfolio_returns)) - 1
    )

    return_change_pp = (
        adjusted_annual_return - baseline_annual_return
    ) * 100

    st.subheader("Portfolio Return Comparison")

    return_col1, return_col2, return_col3 = st.columns(3)

    return_col1.metric(
        "Baseline Annualized Return",
        f"{baseline_annual_return * 100:.2f}%"
    )

    return_col2.metric(
        "Adjusted Annualized Return",
        f"{adjusted_annual_return * 100:.2f}%"
    )

    return_col3.metric(
        "Return Difference",
        f"{return_change_pp:+.2f}%p"
    )


    # 기본 및 변경 포트폴리오의 Sharpe Ratio 비교
    # 비교용 무위험수익률 가정: 연 3%
    risk_free_rate = 0.03

    baseline_sharpe = (
        baseline_returns.mean() * 252 - risk_free_rate
    ) / baseline_vol

    adjusted_sharpe = (
        portfolio_returns.mean() * 252 - risk_free_rate
    ) / portfolio_vol

    sharpe_difference = adjusted_sharpe - baseline_sharpe

    st.subheader("Risk-Adjusted Performance Comparison")

    sharpe_col1, sharpe_col2, sharpe_col3 = st.columns(3)

    sharpe_col1.metric(
        "Baseline Sharpe Ratio",
        f"{baseline_sharpe:.2f}"
    )

    sharpe_col2.metric(
        "Adjusted Sharpe Ratio",
        f"{adjusted_sharpe:.2f}"
    )

    sharpe_col3.metric(
        "Sharpe Difference",
        f"{sharpe_difference:+.2f}"
    )

    if abs(sharpe_difference) < 1e-8:
        st.info("Risk-adjusted performance is unchanged.")
    elif sharpe_difference > 0:
        st.success("Risk-adjusted performance improved.")
    else:
        st.warning("Risk-adjusted performance deteriorated.")


    # 포트폴리오 변경 효과 종합 평가
    st.subheader("Portfolio Reallocation Summary")

    tolerance = 1e-8

    if all(
        abs(weights[etf] - default_weights[etf]) < tolerance

        for etf in default_weights
    ):
        st.info(
            "Portfolio allocation is unchanged from the baseline."
        )

    else:
        if sharpe_difference > tolerance:
            st.success(
                "Risk-adjusted performance improved "
                "relative to the baseline portfolio."
            )
        elif sharpe_difference < -tolerance:
            st.warning(
                "Risk-adjusted performance deteriorated "
                "relative to the baseline portfolio."
            )
        else:
            st.info(
                "Risk-adjusted performance remained approximately unchanged."
            )

        st.write(
            f"Annualized return difference: {return_change_pp:+.2f}%p"
        )

        st.write(
            f"Annualized volatility change: {vol_change_pct:+.2f}%"
        )

        st.write(
            f"95% VaR change: {var_change_pct:+.2f}%"
        )

        st.write(
            f"95% ES change: {es_change_pct:+.2f}%"
        )

# STEP 7-13: VaR Model Comparison — Key Findings

with tab_stress:
    if not stress_available:
        st.warning("Tariff scenario unavailable: complete event dates and VaR history are required.")
    else:
        st.divider()
        st.header("VaR Model Comparison — Key Findings")

        finding_col1, finding_col2 = st.columns(2)

        finding_col1.metric(
            "Historical VaR — Post-Shock Change",
            f"{historical_var_change:+.2f}%"
        )

        finding_col2.metric(
            "EWMA VaR — Post-Shock Change",
            f"{ewma_var_change:+.2f}%"
        )

        st.subheader("Market Shock Sensitivity")

        if ewma_var_change > historical_var_change:
            st.write(
                "EWMA VaR increased more sharply following "
                "the tariff shock, reflecting greater sensitivity "
                "to recent market volatility."
            )
        elif ewma_var_change < historical_var_change:
            st.write(
                "Historical VaR increased more sharply "
                "following the tariff shock."
            )
        else:
            st.write(
                "Both models showed similar relative changes "
                "in estimated risk."
            )

        st.subheader("Backtesting Findings")

        st.write(
            f"Historical VaR exception rate: "
            f"{historical_exception_rate:.2f}%"
        )

        st.write(
            f"EWMA VaR exception rate: "
            f"{ewma_exception_rate:.2f}%"
        )

        if not (np.isfinite(historical_cc_p) and np.isfinite(ewma_cc_p)):
            st.info("Conditional coverage is unavailable for at least one model.")
        elif historical_cc_p >= 0.05 and ewma_cc_p >= 0.05:
            st.info(
                "Neither model's conditional coverage hypothesis "
                "was rejected at the 5% significance level."
            )
        else:
            st.warning(
                "At least one model's conditional coverage "
                "hypothesis was rejected at the 5% significance level."
            )

        st.caption(
            "A stronger response to market shocks or a higher "
            "backtesting p-value does not by itself establish "
            "superior forecasting performance."
        )
