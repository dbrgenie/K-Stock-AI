
import streamlit as st
import pandas as pd
import plotly.express as px
import os

from sqlalchemy import create_engine
import plotly.graph_objects as go

st.set_page_config(
    page_title="K-Stock AI Predictor",
    page_icon="📈",
    layout="wide"
)

st.title("📈 K-Stock AI Predictor")
st.subheader("코스피 · 코스닥 AI 주가 방향 분석")

engine = create_engine("sqlite:///stock_data.db")

import glob
files = sorted(glob.glob("forward_prediction_*.csv"))
file_path = files[-1] if files else None
if not os.path.exists(file_path):
    st.error("prediction_results.csv 파일을 찾을 수 없습니다.")
    st.stop()

df = pd.read_csv(file_path, encoding="utf-8-sig")

df["종합상승점수"] = pd.to_numeric(
    df["종합상승점수"], errors="coerce"
)

df["다음거래일_상승확률"] = pd.to_numeric(
    df["다음거래일_상승확률"], errors="coerce"
)

df["5거래일_상승확률"] = pd.to_numeric(
    df["5거래일_상승확률"], errors="coerce"
)

df = df.dropna(
    subset=[
        "종합상승점수",
        "다음거래일_상승확률",
        "5거래일_상승확률"
    ]
)

df = df.sort_values(
    "종합상승점수",
    ascending=False
)

st.caption(f"현재 분석 종목 수: {len(df):,}개")

st.divider()

col1, col2, col3 = st.columns(3)

col1.metric(
    "전체 분석 종목",
    f"{len(df):,}개"
)

col2.metric(
    "다음 거래일 상승 예상",
    f"{(df['다음거래일_상승확률'] >= 50).sum():,}개"
)

col3.metric(
    "5거래일 상승 예상",
    f"{(df['5거래일_상승확률'] >= 50).sum():,}개"
)

st.divider()

st.header("🏆 AI 상승 예상 종목 TOP 20")

top20 = df.head(20).copy()

st.dataframe(
    top20,
    use_container_width=True,
    hide_index=True
)

st.divider()

st.header("🔍 종목 검색 및 조건별 분석")

keyword = st.text_input(
    "종목명 또는 종목코드 검색"
)

min_next = st.slider(
    "다음 거래일 최소 상승 예측 점수",
    0, 100, 50
)

min_five = st.slider(
    "5거래일 최소 상승 예측 점수",
    0, 100, 50
)

filtered = df[
    (df["다음거래일_상승확률"] >= min_next)
    & (df["5거래일_상승확률"] >= min_five)
]

if keyword:
    filtered = filtered[
        filtered["종목명"].astype(str).str.contains(
            keyword, case=False, na=False
        )
        | filtered["종목코드"].astype(str).str.contains(
            keyword, case=False, na=False
        )
    ]

st.write(f"검색 결과: {len(filtered):,}개 종목")

st.dataframe(
    filtered,
    use_container_width=True,
    hide_index=True
)

st.divider()

st.header("📊 상승 예측 점수 비교")

chart_df = df.head(20).copy()

fig = px.bar(
    chart_df,
    x="종목명",
    y=[
        "다음거래일_상승확률",
        "5거래일_상승확률"
    ],
    barmode="group",
    title="AI 예측 상승 점수 TOP 20",
    labels={
        "value": "상승 예측 점수 (%)",
        "variable": "예측 기간",
        "종목명": "종목"
    }
)

st.plotly_chart(
    fig,
    use_container_width=True
)

st.download_button(
    "📥 전체 예측 결과 CSV 다운로드",
    data=df.to_csv(
        index=False,
        encoding="utf-8-sig"
    ),
    file_name="prediction_results.csv",
    mime="text/csv"
)

st.divider()

st.caption(
    "주의: AI 예측 점수는 참고용이며 투자 수익을 보장하지 않습니다. "
    "현재 모델의 검증 성능은 제한적입니다."
)


# ==========================================
# 개별 종목 상세 AI 분석
# ==========================================

st.divider()

st.header("🔎 개별 종목 상세 AI 분석")

stock_options = df[
    ["종목명", "종목코드"]
].drop_duplicates().copy()

stock_options["선택항목"] = (
    stock_options["종목명"].astype(str)
    + " ("
    + stock_options["종목코드"].astype(str)
    + ")"
)

selected_stock = st.selectbox(
    "상세 분석할 종목을 선택하세요",
    stock_options["선택항목"].tolist()
)

selected_row = stock_options[
    stock_options["선택항목"] == selected_stock
].iloc[0]

stock = df[
    df["종목코드"].astype(str)
    == str(selected_row["종목코드"])
].iloc[0]

st.subheader(
    f"{stock['종목명']} ({stock['종목코드']})"
)

col1, col2, col3 = st.columns(3)

col1.metric(
    "최근 종가",
    f"{float(stock['Close']):,.0f}원"
)

col2.metric(
    "다음 거래일 상승 점수",
    f"{float(stock['다음거래일_상승확률']):.2f}%"
)

col3.metric(
    "5거래일 상승 점수",
    f"{float(stock['5거래일_상승확률']):.2f}%"
)

st.subheader("예측 방향")

if stock["다음거래일_상승확률"] >= 50:
    st.success("다음 거래일: 상승 예상")
else:
    st.warning("다음 거래일: 하락 예상")

if stock["5거래일_상승확률"] >= 50:
    st.success("5거래일 후: 상승 예상")
else:
    st.warning("5거래일 후: 하락 예상")

chart_data = pd.DataFrame({
    "예측 기간": ["다음 거래일", "5거래일 후"],
    "상승 예측 점수": [
        stock["다음거래일_상승확률"],
        stock["5거래일_상승확률"]
    ]
})

fig_detail = px.bar(
    chart_data,
    x="예측 기간",
    y="상승 예측 점수",
    text="상승 예측 점수",
    range_y=[0, 100]
)

fig_detail.update_traces(
    texttemplate="%{text:.2f}%",
    textposition="outside"
)

st.plotly_chart(
    fig_detail,
    width="stretch"
)

st.warning(
    "AI 예측 점수는 참고용이며 실제 주가 상승을 보장하지 않습니다."
)

st.divider()
st.header("📊 실제 주가 흐름 및 이동평균선")

ticker = str(selected_row["종목코드"])

price_history = pd.read_sql(
    """
    SELECT Date, Open, High, Low, Close, Volume
    FROM stock_prices_all
    WHERE 종목코드 = :ticker
    ORDER BY Date
    """,
    engine,
    params={"ticker": ticker}
)

if price_history.empty:
    st.warning("해당 종목의 주가 데이터가 없습니다.")
else:
    price_history["Date"] = pd.to_datetime(price_history["Date"])
    price_history["Close"] = pd.to_numeric(price_history["Close"], errors="coerce")
    price_history["Volume"] = pd.to_numeric(price_history["Volume"], errors="coerce")

    price_history = price_history.dropna(subset=["Close"])
    price_history["MA5"] = price_history["Close"].rolling(5).mean()
    price_history["MA20"] = price_history["Close"].rolling(20).mean()

    fig_stock = go.Figure()

    fig_stock.add_trace(go.Scatter(
        x=price_history["Date"],
        y=price_history["Close"],
        name="종가",
        line=dict(width=2)
    ))

    fig_stock.add_trace(go.Scatter(
        x=price_history["Date"],
        y=price_history["MA5"],
        name="5일 이동평균"
    ))

    fig_stock.add_trace(go.Scatter(
        x=price_history["Date"],
        y=price_history["MA20"],
        name="20일 이동평균"
    ))

    fig_stock.update_layout(
        title=f"{selected_stock} 주가 및 이동평균선",
        xaxis_title="날짜",
        yaxis_title="주가(원)",
        hovermode="x unified"
    )

    st.plotly_chart(fig_stock, width="stretch")

    fig_volume = px.bar(
        price_history.tail(60),
        x="Date",
        y="Volume",
        title="최근 60거래일 거래량"
    )

    st.plotly_chart(fig_volume, width="stretch")


st.divider()
st.header("🧠 기술적 분석 및 매매 참고 신호")

if price_history.empty:
    st.warning("해당 종목의 주가 데이터가 없어 기술적 분석을 생략합니다.")
else:
    latest = price_history.iloc[-1]

    ma5 = latest["MA5"]
    ma20 = latest["MA20"]

    # RSI 계산
    delta = price_history["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()

    rs = avg_gain / avg_loss.replace(0, float("nan"))
    rsi = 100 - (100 / (1 + rs))

    latest_rsi = rsi.iloc[-1]

    # 거래량 분석
    price_history["Volume_MA20"] = (
        price_history["Volume"].rolling(20).mean()
    )

    latest_volume = latest["Volume"]
    average_volume = price_history["Volume_MA20"].iloc[-1]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "5일 이동평균",
        f"{ma5:,.0f}원" if pd.notna(ma5) else "데이터 부족"
    )

    col2.metric(
        "20일 이동평균",
        f"{ma20:,.0f}원" if pd.notna(ma20) else "데이터 부족"
    )

    col3.metric(
        "RSI",
        f"{latest_rsi:.2f}" if pd.notna(latest_rsi) else "계산 불가"
    )

    st.subheader("📌 분석 결과")

    if pd.notna(ma5) and pd.notna(ma20):
        if ma5 > ma20:
            st.success("단기 추세: 5일선이 20일선 위에 있습니다.")
        elif ma5 < ma20:
            st.warning("단기 추세: 5일선이 20일선 아래에 있습니다.")
        else:
            st.info("단기 추세: 이동평균선이 비슷합니다.")

    if pd.notna(latest_rsi):
        if latest_rsi >= 70:
            st.warning("RSI: 과매수 구간입니다.")
        elif latest_rsi <= 30:
            st.success("RSI: 과매도 구간입니다.")
        else:
            st.info("RSI: 일반적인 범위입니다.")

    if pd.notna(latest_volume) and pd.notna(average_volume):
        if latest_volume > average_volume:
            st.info("거래량: 최근 거래량이 20일 평균보다 많습니다.")
        else:
            st.info("거래량: 최근 거래량이 20일 평균보다 적습니다.")

    st.caption(
        "기술적 지표는 과거 가격과 거래량을 바탕으로 계산한 참고 자료입니다. "
        "매수·매도 판단이나 수익을 보장하지 않습니다."
    )

st.divider()
st.header("🏆 AI 종합 추천 종목 순위")

with st.spinner("전체 종목의 기술적 지표를 분석하고 있습니다..."):

    # 전체 종목의 주가 데이터 불러오기
    prices = pd.read_sql(
        """
        SELECT 종목코드, Date, Close, Volume
        FROM stock_prices_all
        ORDER BY 종목코드, Date
        """,
        engine
    )

    prices["종목코드"] = prices["종목코드"].astype(str)
    prices["Close"] = pd.to_numeric(prices["Close"], errors="coerce")
    prices["Volume"] = pd.to_numeric(prices["Volume"], errors="coerce")

    prices = prices.dropna(subset=["Close"])
    grouped = prices.groupby("종목코드", sort=False)

    # 이동평균선
    prices["MA5"] = grouped["Close"].transform(
        lambda x: x.rolling(5).mean()
    )
    prices["MA20"] = grouped["Close"].transform(
        lambda x: x.rolling(20).mean()
    )

    # RSI 계산
    change = grouped["Close"].diff()
    gain = change.clip(lower=0)
    loss = -change.clip(upper=0)

    avg_gain = gain.groupby(prices["종목코드"]).transform(
        lambda x: x.rolling(14).mean()
    )
    avg_loss = loss.groupby(prices["종목코드"]).transform(
        lambda x: x.rolling(14).mean()
    )

    rs = avg_gain / avg_loss.replace(0, float("nan"))
    prices["RSI"] = 100 - (100 / (1 + rs))
    prices["RSI"] = prices["RSI"].fillna(50)

    # 거래량 평균
    prices["Volume_MA20"] = prices.groupby(
        "종목코드"
    )["Volume"].transform(
        lambda x: x.rolling(20).mean()
    )

    # 종목별 최신 데이터만 추출
    latest_prices = prices.groupby(
        "종목코드", sort=False
    ).tail(1).copy()

    latest_prices["거래량비율"] = (
        latest_prices["Volume"]
        / latest_prices["Volume_MA20"].replace(0, float("nan"))
    )

    # AI 예측 결과와 기술적 지표 결합
    ranking = df.drop(columns=["RSI"], errors="ignore").copy()
    ranking["종목코드"] = ranking["종목코드"].astype(str)

    ranking = ranking.merge(
        latest_prices[
            ["종목코드", "MA5", "MA20", "RSI", "거래량비율"]
        ],
        on="종목코드",
        how="left"
    )

    # 기술적 지표 점수
    ranking["추세점수"] = (
        ranking["MA5"] > ranking["MA20"]
    ).astype(float) * 100

    ranking["RSI점수"] = ranking["RSI"].apply(
        lambda x: 100 if 40 <= x <= 65
        else 70 if 30 <= x <= 70
        else 30
    )

    ranking["거래량점수"] = ranking["거래량비율"].apply(
        lambda x: 100 if pd.notna(x) and x >= 1.5
        else 80 if pd.notna(x) and x >= 1
        else 50
    )

    # 종합 점수 계산
    ranking["종합분석점수"] = (
        ranking["다음거래일_상승확률"] * 0.40
        + ranking["5거래일_상승확률"] * 0.30
        + ranking["추세점수"] * 0.15
        + ranking["RSI점수"] * 0.10
        + ranking["거래량점수"] * 0.05
    )

    ranking = ranking.sort_values(
        "종합분석점수", ascending=False
    )

st.success(f"총 {len(ranking):,}개 종목의 종합 분석 완료!")

st.subheader("🥇 종합 분석 TOP 20")

display_columns = [
    "종목명",
    "종목코드",
    "종합분석점수",
    "다음거래일_상승확률",
    "5거래일_상승확률",
    "추세점수",
    "RSI",
    "거래량비율"
]

st.dataframe(
    ranking[display_columns].head(20).round(2),
    width="stretch",
    hide_index=True
)

st.download_button(
    "📥 종합 분석 순위 CSV 다운로드",
    ranking[display_columns].to_csv(
        index=False, encoding="utf-8-sig"
    ),
    file_name="ai_comprehensive_ranking.csv",
    mime="text/csv"
)

st.caption(
    "종합분석점수는 AI 예측과 기술적 지표를 가중 합산한 실험적 참고 점수입니다. "
    "실제 상승 확률이나 투자 수익을 의미하지 않습니다."
)

st.divider()
st.header("🔬 AI 종목별 점수 상세 분석")

rank_options = (
    ranking["종목명"].astype(str)
    + " ("
    + ranking["종목코드"].astype(str)
    + ")"
).tolist()

selected_rank = st.selectbox(
    "상세 분석할 추천 종목 선택",
    rank_options,
    key="rank_detail_select"
)

rank_index = rank_options.index(selected_rank)
detail = ranking.iloc[rank_index]

st.subheader(
    f"{detail['종목명']} ({detail['종목코드']})"
)

col1, col2, col3 = st.columns(3)

col1.metric(
    "종합분석점수",
    f"{detail['종합분석점수']:.2f}점"
)

col2.metric(
    "다음 거래일 상승 점수",
    f"{detail['다음거래일_상승확률']:.2f}%"
)

col3.metric(
    "5거래일 상승 점수",
    f"{detail['5거래일_상승확률']:.2f}%"
)

score_data = pd.DataFrame({
    "분석 항목": [
        "다음 거래일 AI",
        "5거래일 AI",
        "이동평균 추세",
        "RSI",
        "거래량"
    ],
    "점수": [
        detail["다음거래일_상승확률"] * 0.40,
        detail["5거래일_상승확률"] * 0.30,
        detail["추세점수"] * 0.15,
        detail["RSI점수"] * 0.10,
        detail["거래량점수"] * 0.05
    ]
})

fig_score = px.bar(
    score_data,
    x="분석 항목",
    y="점수",
    text="점수",
    title="종합분석점수 구성"
)

fig_score.update_traces(
    texttemplate="%{text:.2f}점",
    textposition="outside"
)

st.plotly_chart(fig_score, width="stretch")

st.subheader("📋 기술적 지표")

st.write(
    f"5일 이동평균: {detail['MA5']:,.0f}원"
    if pd.notna(detail["MA5"]) else "5일 이동평균: 데이터 부족"
)

st.write(
    f"20일 이동평균: {detail['MA20']:,.0f}원"
    if pd.notna(detail["MA20"]) else "20일 이동평균: 데이터 부족"
)

st.write(f"RSI: {detail['RSI']:.2f}")
st.write(f"거래량 비율: {detail['거래량비율']:.2f}배")

st.caption(
    "각 항목의 막대는 종합점수에 반영된 가중 점수입니다. "
    "투자 수익이나 실제 상승 확률을 의미하지 않습니다."
)