# Cross-Asset Risk Dashboard

### [🚀 Launch Interactive Dashboard](https://cross-asset-risk-dashboard-2zzjqzdvdjsincgbuoy5pt.streamlit.app/)

![Cross-Asset Risk Dashboard Overview](assets/dashboard_overview.png)

**Python · Streamlit 기반 크로스자산 ETF 포트폴리오 위험 측정 및 VaR 모델 검증 대시보드**

미국 주식, 장기국채, 금, 원유 선물, 미국 달러에 노출되는 6개 ETF로 포트폴리오를 구성하고, 자산배분 변화에 따른 시장위험과 하방손실, 역사적 시장 충격에 대한 반응, VaR 모델의 통계적 검증 결과를 분석하는 개인 프로젝트입니다.

이 프로젝트는 위험지표를 단순히 계산하는 데 그치지 않고 **위험 측정 → 모델 검증 → 스트레스 테스트 → 포트폴리오 조정 효과 평가**라는 일관된 분석 흐름을 구현하는 데 목적이 있습니다.

> **분석 범위:** 과거 ETF 가격 데이터를 활용한 역사적 위험 분석 및 포트폴리오 시뮬레이션입니다. 실시간 위험 모니터링이나 투자 추천 서비스가 아니며, 표시된 결과는 분석 기간과 투자 비중에 따라 달라집니다.

---

## 1. 프로젝트 개요 (Project Overview)

| 항목 | 내용 |
|---|---|
| 개발 언어 | Python |
| 대시보드 프레임워크 | Streamlit |
| 데이터 처리 | pandas, NumPy |
| 통계 분석 | SciPy |
| 시각화 | Altair, Matplotlib |
| 데이터 수집 | yfinance |
| 분석 대상 | SPY, QQQ, TLT, GLD, USO, UUP |
| 데이터 주기 | 일별 조정가격 및 단순수익률 |
| 주요 위험지표 | Volatility, VaR, Expected Shortfall, MDD, Sharpe Ratio |
| 모델 검증 | Kupiec POF, Christoffersen Independence 및 Conditional Coverage |
| 추가 분석 | Euler Risk Contribution, Historical Stress Testing, Portfolio Simulation |

### 기본 포트폴리오

| ETF | 주요 자산 노출 | 기본 비중 |
|---|---|---:|
| SPY | 미국 대형주(S&P 500) | 30% |
| QQQ | 미국 나스닥 100 주식 | 20% |
| TLT | 미국 장기국채 | 20% |
| GLD | 금 | 15% |
| USO | 원유 선물 기반 ETF | 10% |
| UUP | 미국 달러 지수 관련 ETF | 5% |
| **합계** | | **100%** |

이 포트폴리오는 서로 다른 자산군을 결합해 자산 간 상관관계와 분산투자 효과를 살펴보기 위한 분석용 구성입니다.

사이드바에서 ETF 비중을 조정하고 **Apply Weights** 버튼을 누르면 변경된 포트폴리오의 위험·성과 지표를 다시 계산합니다.

초기 비중은 **Baseline Portfolio**, 변경된 비중은 **Adjusted Portfolio**로 구분해 비교합니다.

---

## 2. 대시보드 구성 (Dashboard Features)

대시보드는 5개 분석 탭으로 구성됩니다.

| 탭 | 주요 기능 |
|---|---|
| **Overview** | 포트폴리오 구성, 연율화 변동성, Sharpe Ratio, MDD, Historical VaR·ES, 누적수익률 및 SPY 비교 |
| **Risk Analytics** | ETF별 변동성, 상관관계, 95%·99% VaR/ES, Euler Risk Contribution, 자산 비중 대비 위험기여도 |
| **Model Validation** | 250거래일 Rolling Historical VaR, EWMA VaR, 초과손실 분석, Kupiec·Christoffersen 통계검정 |
| **Stress Testing** | 2025년 4월 관세 충격기 손익 분석, ETF별 손익기여도, 충격 전후 VaR 모델 반응 |
| **Simulation** | 포트폴리오 비중 변경에 따른 위험지표, 연율화 수익률 및 위험조정 성과 비교 |

대시보드 상단의 **Data & Methodology** 메뉴에서는 데이터 기간, 계산 가정, 데이터 정합성 및 품질 검증 결과를 확인할 수 있습니다.

---

## 3. 위험 측정 방법론 (Risk Methodology)

### 3.1 포트폴리오 수익률

포트폴리오는 매 거래일 목표 비중으로 리밸런싱한다고 가정합니다.

```math
r_{p,t}=\sum_{i=1}^{n}w_i r_{i,t}
```

- \(r_{p,t}\): t일 포트폴리오 수익률
- \(w_i\): i번째 ETF의 목표 투자 비중
- \(r_{i,t}\): t일 i번째 ETF의 수익률
- \(n\): 편입 ETF 수

이 계산은 **일별 고정 비중 리밸런싱 전략**을 나타내며, 최초 비중으로 매수한 후 계속 보유하는 Buy & Hold 전략과는 다릅니다.

### 3.2 연율화 변동성 (Annualized Volatility)

포트폴리오 수익률의 표본 표준편차를 252거래일 기준으로 연율화합니다.

```math
\sigma_{p,\mathrm{ann}}=\mathrm{Std}(r_{p,t})\sqrt{252}
```

연율화 변동성은 일별 수익률의 독립성과 분산의 시간 비례 관계를 근사적으로 사용하는 지표입니다.

### 3.3 Value at Risk (VaR)

Historical VaR는 관측된 포트폴리오 일간 수익률의 하위 분위수를 이용합니다.

```math
VaR_{\alpha}=-Q_{1-\alpha}(r_p)
```

- \(\alpha\): 신뢰수준(95% 또는 99%)
- \(Q_{1-\alpha}\): 포트폴리오 수익률의 하위 분위수

예를 들어 1일 95% VaR가 1.16%라면, 과거 수익률 분포를 기준으로 약 5%의 관측일에서 해당 손실 수준을 초과할 수 있다는 뜻입니다.

이는 **최대 손실액**을 의미하지 않습니다.

### 3.4 Expected Shortfall (ES)

Expected Shortfall은 VaR 임계값 이하에 해당하는 수익률의 평균 손실로 추정합니다.

```math
ES_{\alpha}
=
-E[r_p\mid r_p\leq Q_{1-\alpha}(r_p)]
```

ES는 VaR가 직접 설명하지 못하는 꼬리 구간의 손실 규모를 추가적으로 보여줍니다.

본 프로젝트에서는 관측 표본의 하위 분위수 이하 수익률을 평균하는 경험적 방식으로 계산합니다.

### 3.5 Maximum Drawdown (MDD)

누적 자산가치가 이전 최고점에서 얼마나 하락했는지를 측정합니다.

```math
DD_t=\frac{W_t}{\max_{s\leq t}W_s}-1
```

```math
MDD=\min_t DD_t
```

- \(W_t\): t시점 누적 자산가치
- \(DD_t\): t시점 낙폭

### 3.6 Sharpe Ratio

연율화 산술평균 수익률에서 가정한 연간 무위험수익률을 차감하고 연율화 변동성으로 나눕니다.

```math
Sharpe=
\frac{252\bar r_p-r_f}{\sigma_{p,\mathrm{ann}}}
```

- \(\bar r_p\): 평균 일간 포트폴리오 수익률
- \(r_f\): 연간 무위험수익률 가정(3%)

Sharpe Ratio에 사용하는 산술평균 연율화 수익률은 성과 비교표에 표시하는 **연율화 복리수익률(CAGR)**과 계산 방식이 다릅니다.

### 3.7 Euler Risk Contribution

연율화 공분산 행렬을 이용해 포트폴리오 전체 변동성을 자산별로 분해합니다.

```math
\sigma_p=\sqrt{w^\top\Sigma w}
```

```math
RC_i=w_i\frac{(\Sigma w)_i}{\sigma_p}
```

```math
\sum_{i=1}^{n}RC_i=\sigma_p
```

- \(RC_i\): i번째 자산의 부호 있는 절대 위험기여도
- \(\Sigma\): 연율화 수익률 공분산 행렬
- \(w\): 자산 비중 벡터
- \(\sigma_p\): 포트폴리오 연율화 변동성

위험기여율은 각 자산의 위험기여도를 포트폴리오 전체 변동성으로 나누어 계산합니다.

위험기여도 합계는 포트폴리오 변동성과 일치하고, 위험기여율 합계는 100%가 되어야 합니다.

개별 위험기여도는 자산 간 공분산 구조에 따라 음수가 될 수도 있습니다.

---

## 4. VaR 모델 및 백테스팅 (Model Validation)

![VaR Model Validation](assets/dashboard_model_validation.png)

### 4.1 Rolling Historical VaR

최근 **250거래일**의 포트폴리오 수익률을 이용해 5% 하위 분위수를 추정합니다.

추정 시점의 미래 수익률이 포함되지 않도록 계산 결과를 1거래일 이동(`shift(1)`)해 다음 거래일의 손실과 비교합니다.

### 4.2 EWMA Parametric VaR

RiskMetrics 방식의 EWMA(Exponentially Weighted Moving Average) 변동성 추정 방식을 적용합니다.

```math
\sigma_t^2
=
\lambda\sigma_{t-1}^2
+
(1-\lambda)r_{t-1}^2
```

```math
VaR_{95\%,t}=z_{0.95}\sigma_t
```

적용 가정은 다음과 같습니다.

- 감쇠계수 \(\lambda=0.94\)
- 초기 250거래일 수익률의 표본분산을 시작값으로 사용
- 일간 조건부 평균수익률 0
- 수익률의 조건부 정규분포 가정
- \(z_{0.95}\approx1.645\)

전일 수익률과 전일까지의 분산 정보만 사용해 다음 거래일의 조건부 변동성을 추정합니다.

### 4.3 VaR 초과손실(Exception)

실제 포트폴리오 손실이 예측된 VaR 수준보다 클 때 초과손실로 분류합니다.

```math
I_t=
\begin{cases}
1 & \text{if }r_{p,t}<-VaR_t\\
0 & \text{otherwise}
\end{cases}
```

95% VaR에서는 이론적으로 초과손실 비율이 약 5%일 것으로 기대합니다.

### 4.4 통계적 모델 검증

| 검정 | 검증 목적 | 귀무가설 |
|---|---|---|
| **Kupiec POF** | 초과손실 발생 빈도 검증 | 실제 초과확률이 기대확률과 일치 |
| **Christoffersen Independence** | 초과손실의 시간적 독립성 검증 | 연속된 초과손실 사이에 의존성이 없음 |
| **Conditional Coverage** | 초과 빈도와 독립성의 결합 검증 | 올바른 커버리지와 독립성 조건을 충족 |

유의수준은 5%를 사용합니다.

### 4.5 기본 포트폴리오 백테스팅 결과

| 지표 | Historical VaR | EWMA VaR |
|---|---:|---:|
| 관측치 | 1,004 | 1,004 |
| 초과손실 발생 횟수 | 50 | 50 |
| 초과손실 비율 | 4.98% | 4.98% |
| Kupiec p-value | 0.9769 | 0.9769 |
| Independence p-value | 0.1360 | 0.7423 |
| Conditional Coverage p-value | 0.3289 | 0.9470 |

두 모델 모두 해당 표본에서 5% 유의수준의 검정에 의해 귀무가설이 기각되지 않았습니다.

그러나 이는 모델의 정확성이나 미래 예측력이 입증되었다는 뜻은 아닙니다. 특히 p-value만으로 모델의 우열을 결정할 수 없으며, 변동성 변화에 대한 반응과 꼬리손실 예측 성능을 함께 고려해야 합니다.

---

## 5. 역사적 스트레스 테스트 (Historical Stress Testing)

2025년 4월 미국 관세 정책 발표 전후의 시장 급락 및 반등을 역사적 스트레스 시나리오로 선정했습니다.

| 구간 | 분석 기간 |
|---|---|
| 급락 구간 | 2025-04-03 ~ 2025-04-08 |
| 반등일 | 2025-04-09 |
| 전체 이벤트 구간 | 2025-04-02 ~ 2025-04-09 |

분석 항목은 다음과 같습니다.

- 기본 및 변경 포트폴리오의 구간별 누적수익률
- SPY 벤치마크 대비 손실 차이
- ETF별 누적수익률 기여도
- 충격 전·중·후 Historical VaR와 EWMA VaR의 변화
- 스트레스 구간별 VaR 초과손실 발생 횟수

### 주요 분석 결과

| 항목 | 결과 |
|---|---:|
| 기본 포트폴리오 급락기 수익률 | -9.43% |
| SPY 급락기 수익률 | -12.05% |
| 변경 포트폴리오 급락기 수익률 | -7.76% |

급락기에는 기본 포트폴리오의 손실이 SPY보다 작았으며, 분석에 사용한 변경 비중에서는 손실이 추가로 감소했습니다.

ETF별 손익기여도는 매일의 포트폴리오 자산가치를 반영해 계산하고, 기여도 합계가 실제 구간 누적수익률과 일치하는지 확인했습니다.

**해석상 주의:** 역사적 충격 분석은 특정 기간에 발생한 손익을 설명하는 것이며, 향후 동일한 충격이 발생했을 때 같은 손실 감소 효과가 나타난다는 보장은 없습니다.

---

## 6. 포트폴리오 변경 시뮬레이션 (Portfolio Simulation)

### 비교 비중

| ETF | Baseline | Adjusted |
|---|---:|---:|
| SPY | 30% | 20% |
| QQQ | 20% | 10% |
| TLT | 20% | 30% |
| GLD | 15% | 25% |
| USO | 10% | 10% |
| UUP | 5% | 5% |
| **합계** | **100%** | **100%** |

### 주요 위험·성과 비교

| 지표 | Baseline | Adjusted |
|---|---:|---:|
| 연율화 변동성 | 11.92% | **10.48%** |
| 1일 Historical VaR (95%) | 1.16% | **1.01%** |
| 1일 Historical ES (95%) | 1.69% | **1.43%** |
| 연율화 복리수익률 | **10.29%** | 8.52% |
| Sharpe Ratio | **0.63** | 0.55 |
| MDD | -19.12% | -18.70% |

### 리스크관리 관점의 시사점

**첫째, 위험 감소와 위험조정 성과 개선은 서로 다른 개념입니다.**

주식 비중을 낮추고 국채·금 비중을 확대했을 때 변동성, VaR, ES는 모두 감소했습니다. 반면 연율화 복리수익률과 Sharpe Ratio도 하락했습니다.

따라서 위험 수준이 낮아졌다는 사실만으로 포트폴리오의 전체적인 투자 효율성이 개선됐다고 평가할 수 없습니다.

**둘째, 자산 비중과 위험기여도는 동일하지 않습니다.**

각 ETF의 변동성과 다른 ETF와의 상관관계에 따라 포트폴리오 위험기여도가 달라집니다.

따라서 투자 비중뿐 아니라 공분산 구조에 대한 분석이 필요합니다.

**셋째, VaR 모델은 시장 국면에 따라 서로 다르게 반응합니다.**

Historical VaR는 과거 관측치의 이동창을 사용하고, EWMA VaR는 최근 변동성에 더 큰 가중치를 부여합니다.

시장 충격에 대한 추정치의 반응 속도와 백테스팅 결과를 함께 검토해야 합니다.

### 계산 정합성 검증

변경 포트폴리오에서 다음 결과를 확인했습니다.

| 검증 항목 | 결과 |
|---|---:|
| 포트폴리오 연율화 변동성 | 10.4826% |
| ETF별 절대 위험기여도 합계 | 10.4826% |
| ETF별 위험기여율 합계 | 100.0000% |
| 급락기 누적수익률 | 약 -7.76% |
| 급락기 ETF 손익기여도 합계 | 약 -7.76%p |

이는 계산 과정의 내부 일관성을 확인하는 결과이며, 외부 가격 데이터의 정확성이나 모델의 미래 예측력을 보장하는 것은 아닙니다.

---

## 7. 데이터 수집 및 품질 검증 (Data Quality)

### 데이터 수집

`yfinance`를 통해 다음 6개 ETF의 일별 가격 데이터를 수집했습니다.

`SPY`, `QQQ`, `TLT`, `GLD`, `USO`, `UUP`

데이터 다운로드에는 `auto_adjust=True`를 적용해 조정가격 기준의 `Close`를 사용합니다.

분석용 데이터셋은 고정된 기간의 과거 데이터로 보존하며, 다운로드 스크립트를 다시 실행할 경우 데이터 제공자의 수정 및 갱신 정책에 따라 결과가 달라질 수 있습니다.

### 데이터 처리

- `etf_prices.csv`: ETF별 일간 가격
- `etf_returns.csv`: 가격으로부터 계산한 ETF별 일간 단순수익률
- `etf_correlation.csv`: ETF 수익률 상관계수 행렬

일간 수익률은 다음과 같이 계산합니다.

```math
r_{i,t}=\frac{P_{i,t}}{P_{i,t-1}}-1
```

### 검증 절차

- 결측치 및 무한대 검사
- 숫자가 아닌 데이터 탐지
- 날짜 정렬 및 중복 검사
- 0 이하 가격 검사
- 절댓값 20% 초과 일간 수익률 탐지
- 저장된 수익률과 가격 기반 재계산 수익률 비교
- ETF 구성 및 관측 날짜 일치 확인
- 포트폴리오 변동성과 위험기여도 합계 검증
- 스트레스 구간 손익기여도 합계 검증

20%를 초과하는 일간 수익률은 검토 대상 이상치로 표시하지만, 자동으로 잘못된 데이터라고 판단하거나 제거하지 않습니다.

**검증 범위:** 가격과 수익률 파일 사이의 정합성을 확인하며, 시세 제공자의 원천 가격을 외부 독립 데이터와 직접 대조하는 검증과는 구분합니다.

---

## 8. 프로젝트 구조 및 실행 방법 (Getting Started)

### 프로젝트 구조

```text
cross-asset-risk-dashboard/
├── dashboard.py
├── download_data.py
├── calculate_returns.py
├── risk_analysis.py
├── etf_prices.csv
├── etf_returns.csv
├── etf_correlation.csv
├── requirements.txt
├── README.md
├── cumulative_returns.png
├── annual_volatility.png
├── correlation_heatmap.png
├── drawdown_comparison.png
├── var_backtesting.png
└── .gitignore
```

로컬 가상환경 `.venv/`와 백업·테스트 파일은 Git 추적 대상에서 제외합니다.

### 설치 및 실행

**1. 저장소 복제**

```bash
git clone https://github.com/yoonjaecho1212/cross-asset-risk-dashboard.git
cd cross-asset-risk-dashboard
```

현재 저장소는 비공개이므로 접근 권한이 있는 GitHub 계정으로 인증해야 합니다.

**2. 가상환경 생성 및 활성화**

macOS / Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

**3. 의존성 설치**

```bash
python -m pip install -r requirements.txt
```

**4. Streamlit 대시보드 실행**

```bash
python -m streamlit run dashboard.py
```

실행 후 브라우저에서 아래 주소로 접속합니다.

`http://localhost:8501`

### 별도 분석 스크립트

기존 CSV를 이용해 위험지표를 계산하고 그래프를 생성하려면 다음 명령을 실행합니다.

```bash
python risk_analysis.py
```

가격 데이터와 수익률 데이터를 재생성하는 명령은 다음과 같습니다.

```bash
python download_data.py
python calculate_returns.py
```

**주의:** 데이터 재생성 스크립트는 기존 CSV를 덮어쓸 수 있습니다. 재현성을 유지하려면 기존 분석 데이터셋을 별도로 보존한 뒤 실행해야 합니다.

---

## 9. 분석 가정 및 한계 (Limitations)

**1. 과거 데이터 기반 분석**

표시되는 위험·성과 지표는 선택된 과거 데이터셋에 기반합니다. 미래 수익률이나 위험을 보장하지 않습니다.

**2. 고정 비중 리밸런싱**

포트폴리오는 매 거래일 목표 비중으로 리밸런싱한다고 가정합니다. 거래비용, 세금, 슬리피지 및 기타 투자 제약은 반영하지 않습니다.

**3. 정적 데이터**

대시보드를 실행한다고 최신 시세가 자동으로 반영되지는 않습니다.

**4. ETF 대용변수의 한계**

각 ETF는 특정 자산군의 위험 노출을 나타내는 대용변수입니다. 실제 자산과 ETF 사이에는 상품구조, 비용, 추적오차 등의 차이가 존재합니다.

특히 USO는 원유 현물 자체가 아니라 원유 선물 기반 ETF이므로 선물 만기구조와 롤오버 효과의 영향을 받습니다.

**5. 분포 및 모델 위험**

EWMA Parametric VaR는 조건부 정규분포를 가정하므로 두꺼운 꼬리(Fat Tail)와 극단적인 손실을 충분히 설명하지 못할 수 있습니다.

Rolling Historical VaR 역시 과거 표본에 의존하기 때문에 시장 국면 변화에 늦게 반응할 수 있습니다.

**6. 백테스팅의 통계적 한계**

Kupiec 및 Christoffersen 검정에서 귀무가설이 기각되지 않았다는 사실만으로 모델의 우수성이 증명되지는 않습니다.

모델의 상대적 성능을 평가하려면 관측 기간, 검정력 및 추가적인 손실 함수를 함께 고려해야 합니다.

**7. 데이터 라이선스와 재배포**

가격 데이터 제공자의 이용약관 및 데이터 재배포 조건을 확인해야 합니다. 공개 배포 시에는 원본 CSV 제공 방식과 라이선스 문제를 별도로 검토해야 합니다.

---

## 10. 프로젝트 의의 (Project Significance)

본 프로젝트는 증권사 시장위험 및 리스크관리 업무와 연관된 분석 절차를 Python과 Streamlit으로 구현한 개인 취업 포트폴리오입니다.

특히 다음 역량을 보여주는 데 중점을 두었습니다.

- **시장위험 정량화:** 변동성, VaR, ES, MDD 및 위험기여도 계산
- **모델 검증:** Historical·EWMA VaR의 백테스팅과 통계적 검정
- **스트레스 분석:** 실제 역사적 시장 충격을 통한 포트폴리오 손익 평가
- **위험조정 성과 해석:** 위험 축소와 수익성·Sharpe Ratio 변화의 구분
- **데이터 검증:** 입력 데이터의 품질, 계산 정합성 및 분석 가정 점검
- **분석 결과 시각화:** 비전문 사용자도 위험지표와 모델 검증 결과를 탐색할 수 있는 대시보드 구성

핵심 목표는 **위험지표를 계산하는 기술뿐 아니라, 계산 결과가 무엇을 의미하고 어떤 한계를 갖는지 설명할 수 있는 분석 역량**을 보여주는 것입니다.

---

*본 프로젝트는 학습 및 취업 포트폴리오 시연을 위한 자료이며, 투자 권유를 목적으로 하지 않습니다.*