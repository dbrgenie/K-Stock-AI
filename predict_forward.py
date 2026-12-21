import pandas as pd
import numpy as np
import joblib
from datetime import datetime
from sqlalchemy import create_engine

print("=" * 65)
print("K-Stock AI Forward Prediction")
print("신규 데이터 기준 전체 종목 예측")
print("=" * 65)

engine = create_engine("sqlite:///stock_data.db")

print("\n[1/4] 주가 데이터 불러오는 중...")

df = pd.read_sql(
    "SELECT * FROM stock_prices_all",
    engine
)

df["Date"] = pd.to_datetime(df["Date"])

for col in ["Open", "High", "Low", "Close", "Volume"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.sort_values(["종목코드", "Date"])
df = df.drop_duplicates(
    subset=["종목코드", "Date"],
    keep="last"
)

print(f"전체 데이터: {len(df):,}건")
print(f"데이터 최신 날짜: {df['Date'].max().date()}")

print("\n[2/4] 기술적 지표 계산 중...")

def calculate_features(group):
    group = group.copy()

    close = group["Close"]
    volume = group["Volume"]

    group["수익률_1일"] = close.pct_change()
    group["수익률_5일"] = close.pct_change(5)

    group["이동평균_5일"] = (
        close / close.rolling(5).mean() - 1
    )

    group["이동평균_20일"] = (
        close / close.rolling(20).mean() - 1
    )

    group["변동성_20일"] = (
        group["수익률_1일"].rolling(20).std()
    )

    group["거래량_비율"] = (
        volume / volume.rolling(20).mean()
    )

    group["시가_갭"] = (
        group["Open"] / close.shift(1) - 1
    )

    group["고저폭"] = (
        (group["High"] - group["Low"]) / close
    )

    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    group["RSI"] = 100 - (100 / (1 + rs))

    group.loc[
        (avg_loss == 0) & (avg_gain > 0),
        "RSI"
    ] = 100

    return group


stock_codes = df["종목코드"].copy()

df = df.groupby(
    "종목코드",
    group_keys=False
).apply(calculate_features)

df["종목코드"] = stock_codes.loc[df.index].to_numpy()

features = [
    "수익률_1일",
    "수익률_5일",
    "이동평균_5일",
    "이동평균_20일",
    "변동성_20일",
    "거래량_비율",
    "시가_갭",
    "고저폭",
    "RSI"
]

df[features] = df[features].replace(
    [np.inf, -np.inf],
    np.nan
)

latest = (
    df.dropna(subset=features)
    .groupby("종목코드", group_keys=False)
    .tail(1)
    .copy()
)

print(f"분석 가능한 종목: {len(latest):,}개")

print("\n[3/4] 기존 AI 모델 불러오는 중...")

model_next = joblib.load(
    "models/model_next_day.joblib"
)["model"]

model_5days = joblib.load(
    "models/model_5_days.joblib"
)["model"]

X = latest[features]

next_up_index = list(
    model_next.classes_
).index(1)

five_up_index = list(
    model_5days.classes_
).index(1)

latest["다음거래일_상승확률"] = (
    model_next.predict_proba(X)[:, next_up_index] * 100
)

latest["5거래일_상승확률"] = (
    model_5days.predict_proba(X)[:, five_up_index] * 100
)

latest["종합상승점수"] = (
    latest["다음거래일_상승확률"] * 0.5
    + latest["5거래일_상승확률"] * 0.5
)

latest["다음거래일_예측"] = np.where(
    latest["다음거래일_상승확률"] >= 50,
    "상승",
    "하락"
)

latest["5거래일_예측"] = np.where(
    latest["5거래일_상승확률"] >= 50,
    "상승",
    "하락"
)

print("\n[4/4] 신규 검증 결과 저장 중...")

results = latest.sort_values(
    "종합상승점수",
    ascending=False
)

columns = [
    "종목코드",
    "종목명",
    "시장",
    "Date",
    "Close",
    "이동평균_5일",
    "이동평균_20일",
    "거래량_비율",
    "RSI",
    "다음거래일_예측",
    "다음거래일_상승확률",
    "5거래일_예측",
    "5거래일_상승확률",
    "종합상승점수"
]

columns = [
    col for col in columns
    if col in results.columns
]

results[columns].to_csv(
    f"forward_prediction_{datetime.today().strftime('%Y%m%d')}.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 75)
print("신규 데이터 AI 예측 TOP 20")
print("=" * 75)

for i, (_, row) in enumerate(results.head(20).iterrows(), 1):
    print(
        f"{i:2d}. {row['종목명']} ({row['종목코드']}) | "
        f"종가 {row['Close']:,.0f}원 | "
        f"다음 거래일 {row['다음거래일_상승확률']:.2f}% | "
        f"5거래일 {row['5거래일_상승확률']:.2f}%"
    )

print("\n저장 파일: forward_prediction_20261221.csv")
print("기존 모델은 재학습하지 않았습니다.")
print("기존 prediction_results.csv도 변경하지 않았습니다.")
print("=" * 75)