import yfinance as yf
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import plotly.graph_objects as go
import numpy as np

st.set_page_config(page_title="주가 예측 대시보드", layout="wide")

st.title("📈 주가 예측 대시보드")

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #f8fbff 0%, #eef4ff 100%);
}

h1 {
    color: #1f2937;
    font-size: 42px !important;
    font-weight: 800 !important;
}

[data-testid="stMetric"] {
    background: white;
    padding: 22px;
    border-radius: 18px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.08);
    border: 1px solid #e5e7eb;
}

[data-testid="stMetricLabel"] {
    font-size: 16px;
    color: #6b7280;
}

[data-testid="stMetricValue"] {
    font-size: 28px;
    font-weight: 800;
    color: #111827;
}

.stSelectbox > div > div {
    border-radius: 14px;
}

div[data-testid="stExpander"] {
    background: white;
    border-radius: 16px;
    border: 1px solid #e5e7eb;
}
</style>
""", unsafe_allow_html=True)

st.caption("Random Forest 모델을 활용한 다음 거래일 종가 예측 웹앱")

stocks = {
    "삼성전자": "005930.KS",
    "SK하이닉스": "000660.KS",
    "카카오": "035720.KQ",
    "네이버": "035420.KS",
    "LG에너지솔루션": "373220.KS",
    "애플": "AAPL",
    "테슬라": "TSLA",
    "엔비디아": "NVDA",
    "QQQ": "QQQ",
    "S&P500 ETF": "SPY"
}

mode = st.radio("종목 선택 방식", ["리스트 선택", "직접 입력"])

if mode == "리스트 선택":
    selected = st.selectbox("종목 선택", list(stocks.keys()))
    ticker = stocks[selected]
    display_name = selected
else:
    ticker = st.text_input("티커 입력 (예: AAPL, TSLA, 005930.KS)", "AAPL")
    display_name = ticker

@st.cache_data
def load_data(ticker):
    df = yf.download(
        ticker,
        start="2023-01-01",
        auto_adjust=False,
        progress=False
    )

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    return df

df = load_data(ticker)

if df.empty:
    st.error("데이터를 불러오지 못했습니다. 티커를 다시 확인해주세요.")
    st.stop()

currency = "원" if ticker.endswith((".KS", ".KQ")) else "$"

df["MA5"] = df["Close"].rolling(5).mean()
df["MA20"] = df["Close"].rolling(20).mean()
df["Return"] = df["Close"].pct_change()
df["Volatility"] = df["Return"].rolling(5).std()
df["Target_Return"] = df["Return"].shift(-1)

df = df.dropna()

if len(df) < 50:
    st.error("데이터가 부족해서 모델을 학습할 수 없습니다.")
    st.stop()

features = ["Close", "MA5", "MA20", "Return", "Volatility"]

X = df[features]
y = df["Target_Return"]

split = int(len(df) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]
y_train = y.iloc[:split]
y_test = y.iloc[split:]

model = RandomForestRegressor(
    n_estimators=300,
    random_state=42
)

model.fit(X_train, y_train)

predicted_return = model.predict(X_test)

test_df = df.iloc[split:].copy()
test_df["Predicted_Close"] = test_df["Close"] * (1 + predicted_return)

mae = mean_absolute_error(test_df["Close"], test_df["Predicted_Close"])
rmse = np.sqrt(mean_squared_error(test_df["Close"], test_df["Predicted_Close"]))

latest_features = X.iloc[-1:]
latest_close = df["Close"].iloc[-1]

next_return = model.predict(latest_features)[0]
next_price = latest_close * (1 + next_return)
change_rate = ((next_price - latest_close) / latest_close) * 100

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        label=f"{display_name} 현재 종가",
        value=f"{latest_close:,.0f}{currency}"
    )

with col2:
    st.metric(
        label="다음 거래일 예상 종가",
        value=f"{next_price:,.0f}{currency}",
        delta=f"{change_rate:.2f}%"
    )

with col3:
    st.metric(
        label="모델 평균 오차(MAE)",
        value=f"{mae:,.0f}{currency}"
    )

st.divider()

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=test_df.index,
    y=test_df["Close"],
    mode="lines",
    name="실제 종가"
))

fig.add_trace(go.Scatter(
    x=test_df.index,
    y=test_df["Predicted_Close"],
    mode="lines",
    name="예측 종가"
))

fig.add_trace(go.Scatter(
    x=df.index,
    y=df["MA5"],
    mode="lines",
    name="5일 이동평균선",
    line=dict(dash="dot")
))

fig.add_trace(go.Scatter(
    x=df.index,
    y=df["MA20"],
    mode="lines",
    name="20일 이동평균선",
    line=dict(dash="dash")
))

fig.update_layout(
    title=f"{display_name} 실제 종가 vs 예측 종가",
    xaxis_title="날짜",
    yaxis_title=f"가격({currency})",
    hovermode="x unified",
    height=550
)

st.plotly_chart(fig, use_container_width=True, key="main_chart")

st.subheader("📊 여러 종목 비교")

compare_list = st.multiselect(
    "비교할 종목 선택",
    list(stocks.keys()),
    default=["삼성전자", "QQQ"]
)

if len(compare_list) >= 2:
    fig_compare = go.Figure()

    for name in compare_list:
        code = stocks[name]
        data = yf.download(
            code,
            start="2023-01-01",
            auto_adjust=False,
            progress=False
        )

        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        if data.empty:
            continue

        normalized = data["Close"] / data["Close"].iloc[0] * 100

        fig_compare.add_trace(go.Scatter(
            x=data.index,
            y=normalized,
            mode="lines",
            name=name
        ))

    fig_compare.update_layout(
        title="종목 비교 (시작일을 100으로 맞춘 상대 수익률)",
        yaxis_title="상대 수익률",
        height=500
    )

    st.plotly_chart(fig_compare, use_container_width=True, key="compare_chart")

with st.expander("📌 이 모델은 어떻게 예측하나요?"):
    st.write("""
    이 대시보드는 과거 주가 데이터를 바탕으로 다음 거래일의 종가를 예측합니다.

    사용한 주요 특성은 다음과 같습니다.

    - 현재 종가
    - 5일 이동평균선
    - 20일 이동평균선
    - 일별 수익률
    - 최근 변동성

    모델은 Random Forest Regressor를 사용했습니다.
    단, 주가는 뉴스, 금리, 환율, 기업 실적 등 다양한 요인의 영향을 받기 때문에
    이 결과는 실제 투자 판단이 아니라 학습용 참고 자료로 활용해야 합니다.
    """)

with st.expander("📊 성능 지표 설명"):
    st.write(f"""
    - MAE는 평균 절대 오차를 의미합니다.
    - 현재 모델의 MAE는 약 **{mae:,.0f}{currency}**입니다.
    - RMSE는 큰 오차에 더 민감한 지표이며, 현재 RMSE는 약 **{rmse:,.0f}{currency}**입니다.
    """)