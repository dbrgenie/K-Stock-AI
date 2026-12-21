
import os
import shutil
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sqlalchemy import create_engine
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score


# ==========================================
# K-Stock AI 주간 안전 재학습
# ==========================================

print("=" * 65)
print("K-Stock AI 주간 모델 재학습")
print("기존 모델보다 성능이 좋아질 때만 교체합니다.")
print("=" * 65)

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

FEATURES = [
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

HORIZONS = {
    1: "model_next_day.joblib",
    5: "model_5_days.joblib"
}

# 기존 모델보다 최소 0.01 이상 높아야 교체
MIN_IMPROVEMENT = 0.01


# ==========================================
# 1. 데이터 불러오기
# ==========================================

print("\n[1/5] 주가 데이터 불러오는 중...")

engine = create_engine("sqlite:///stock_data.db")

df = pd.read_sql(
    "SELECT * FROM stock_prices_all",
    engine
)

required = [
    "Date", "Open", "High", "Low",
    "Close", "Volume", "종목코드"
]

missing = [col for col in required if col not in df.columns]

if missing:
    raise ValueError(f"필수 데이터가 없습니다: {missing}")

df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

for col in ["Open", "High", "Low", "Close", "Volume"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df["종목코드"] = (
    df["종목코드"]
    .astype(str)
    .str.replace(r"\.0$", "", regex=True)
    .str.zfill(6)
)

df = df.dropna(
    subset=["Date", "Open", "High", "Low", "Close", "Volume"]
)

df = df.sort_values(["종목코드", "Date"])

df = df.drop_duplicates(
    subset=["종목코드", "Date"],
    keep="last"
)

print(f"전체 데이터: {len(df):,}건")


# ==========================================
# 2. 기술적 지표 계산
# ==========================================

print("\n[2/5] 기술적 지표 계산 중...")


def calculate_features(group):
    group = group.copy()
    group["종목코드"] = group.name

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


df = df.groupby(
    "종목코드",
    group_keys=False
).apply(calculate_features)

df[FEATURES] = df[FEATURES].replace(
    [np.inf, -np.inf],
    np.nan
)

# 검증 기간은 최근 60거래일.
# 마지막 5거래일은 5일 뒤 정답을 알 수 없으므로 제외합니다.

all_dates = sorted(df["Date"].dropna().unique())

if len(all_dates) < 120:
    raise ValueError("재학습에 필요한 거래일 데이터가 부족합니다.")

validation_end = all_dates[-6]


print(f"검증 종료일: {pd.Timestamp(validation_end).date()}")


# ==========================================
# 3. 새 모델 학습 및 기존 모델 비교
# ==========================================

print("\n[3/5] 기존 모델과 새 모델 비교 중...")


for horizon, filename in HORIZONS.items():

    print("\n" + "-" * 55)
    print(f"{horizon}거래일 모델 평가")

    model_path = MODEL_DIR / filename

    if not model_path.exists():
        print("기존 모델 파일이 없어 안전을 위해 건너뜁니다.")
        continue
    old_bundle = joblib.load(model_path)

    # 미래 종가 생성
    future_close = (
        df.groupby("종목코드")["Close"]
        .shift(-horizon)
    )

    data = df.copy()

    data["target"] = np.where(
        future_close.notna(),
        (future_close > data["Close"]).astype(float),
        np.nan
    )

    data = data.dropna(
        subset=FEATURES + ["target"]
    )
    
    old_end = pd.to_datetime(old_bundle["train_end_date"])
    eligible = [d for d in all_dates if d > old_end]
    if not eligible:
        print("새 검증 데이터가 없어 기존 모델을 유지합니다.")
        continue

    validation_start = max(all_dates[-35], eligible[0])
    print(f"검증 시작일: {pd.Timestamp(validation_start).date()}")

    
    idx = list(all_dates).index(validation_start)
    train_end = all_dates[idx - 5]
    train = data[data["Date"] < train_end]

    validation = data[
        (data["Date"] >= validation_start)
        & (data["Date"] <= validation_end)
    ]

    if len(train) < 1000 or len(validation) < 100:
        print("학습 또는 검증 데이터가 부족하여 건너뜁니다.")
        continue

    if train["target"].nunique() < 2:
        print("학습 데이터에 상승/하락 클래스가 부족합니다.")
        continue

    if validation["target"].nunique() < 2:
        print("검증 데이터에 상승/하락 클래스가 부족합니다.")
        continue

    X_train = train[FEATURES]
    y_train = train["target"].astype(int)

    X_valid = validation[FEATURES]
    y_valid = validation["target"].astype(int)

    # 기존 모델 불러오기
    

    old_model = old_bundle["model"]
    old_features = old_bundle.get("features", FEATURES)

    if old_features != FEATURES:
        print("기존 모델의 입력 특성이 달라 건너뜁니다.")
        continue

    if 1 not in old_model.classes_:
        print("기존 모델의 상승 클래스가 없어 건너뜁니다.")
        continue

    old_predictions = old_model.predict(X_valid)

    old_score = balanced_accuracy_score(
        y_valid,
        old_predictions
    )

    # 새 모델 학습
    new_model = RandomForestClassifier(
        n_estimators=150,
        max_depth=12,
        min_samples_leaf=20,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    new_model.fit(X_train, y_train)

    new_predictions = new_model.predict(X_valid)

    new_score = balanced_accuracy_score(
        y_valid,
        new_predictions
    )

    print(f"기존 모델 점수: {old_score:.4f}")
    print(f"새 모델 점수:   {new_score:.4f}")
    print(f"점수 차이:      {new_score - old_score:+.4f}")

    # 새 모델이 충분히 좋아진 경우에만 교체
    if new_score >= old_score + MIN_IMPROVEMENT:

        candidate_path = MODEL_DIR / (filename + ".candidate")

        new_bundle = {
            "model": new_model,
            "features": FEATURES,
            "horizon": horizon,
            "train_end_date": str(train["Date"].max()),
            "test_start_date": str(validation_start),
            "validation_end_date": str(validation_end),
            "validation_balanced_accuracy": float(new_score),
            "previous_balanced_accuracy": float(old_score)
        }

        try:
            # 임시 파일에 먼저 저장
            joblib.dump(new_bundle, candidate_path)

            # 저장된 파일 확인
            check_bundle = joblib.load(candidate_path)

            if "model" not in check_bundle:
                raise ValueError("새 모델 파일 검증 실패")

            # 기존 모델을 백업하고 새 모델 교체
            backup_path = MODEL_DIR / (filename + ".backup")

            shutil.copy2(model_path, backup_path)

            os.replace(candidate_path, model_path)

            print("새 모델 성능 향상! 기존 모델을 교체했습니다.")

        except Exception:
            if candidate_path.exists():
                candidate_path.unlink()

            raise

    else:
        print("성능 향상이 충분하지 않습니다.")
        print("기존 모델을 그대로 유지합니다.")


# ==========================================
# 4. 완료
# ==========================================

print("\n[4/5] 재학습 작업 완료")

print("\n[5/5] 결과")
print("기존 모델은 성능이 개선된 경우에만 교체됩니다.")
print("주간 재학습 종료")
print("=" * 65)
