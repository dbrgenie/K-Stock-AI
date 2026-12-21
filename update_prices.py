
import pandas as pd
import FinanceDataReader as fdr
from sqlalchemy import create_engine
from datetime import datetime, timedelta
import time
import sqlite3

print("=" * 60)
print("K-Stock AI - 안전한 주가 데이터 업데이트")
print("=" * 60)

DB_FILE = "stock_data.db"
engine = create_engine(f"sqlite:///{DB_FILE}")

# 종목 목록
stocks = pd.read_sql(
    "SELECT * FROM stock_universe",
    engine
)

# 종목별 마지막 저장 날짜 확인
conn = sqlite3.connect(DB_FILE)

last_dates = pd.read_sql_query(
    """
    SELECT 종목코드, MAX(Date) AS 마지막날짜
    FROM stock_prices_all
    GROUP BY 종목코드
    """,
    conn
)

conn.close()

last_dates["종목코드"] = (
    last_dates["종목코드"].astype(str).str.zfill(6)
)

last_date_map = dict(
    zip(last_dates["종목코드"], last_dates["마지막날짜"])
)

print(f"전체 종목: {len(stocks):,}개")
print(f"기존 데이터 보유 종목: {len(last_date_map):,}개")

failed = []
updated_count = 0
saved_rows = 0

for i, row in enumerate(
    stocks.itertuples(index=False),
    start=1
):
    ticker = str(row.종목코드).zfill(6)
    name = row.종목명
    market = row.시장

    last_date = last_date_map.get(ticker)

    if last_date:
        start_date = (
            pd.to_datetime(last_date).date()
            + timedelta(days=1)
        )
    else:
        start_date = datetime.today().date() - timedelta(days=365)

    end_date = datetime.today().date()

    start = start_date.strftime("%Y-%m-%d")
    end = end_date.strftime("%Y-%m-%d")

    if start_date > end_date:
        continue

    print(f"\n[{i}/{len(stocks)}] {name} ({ticker})")
    print(f"수집 기간: {start} ~ {end}")

    try:
        df = fdr.DataReader(ticker, start, end)

        if df.empty:
            print("신규 데이터 없음")
            continue

        df = df.reset_index()

        df["종목코드"] = ticker
        df["종목명"] = name
        df["시장"] = market

        # 날짜 열 이름 통일
        if "Date" not in df.columns:
            if "index" in df.columns:
                df = df.rename(columns={"index": "Date"})
            else:
                df = df.rename(
                    columns={df.columns[0]: "Date"}
                )

        df["Date"] = pd.to_datetime(df["Date"])

        # 기존 DB에 없는 날짜만 저장
        conn = sqlite3.connect(DB_FILE)

        existing = pd.read_sql_query(
            """
            SELECT Date
            FROM stock_prices_all
            WHERE 종목코드 = ?
            """,
            conn,
            params=(ticker,)
        )

        conn.close()

        if not existing.empty:
            existing_dates = set(
                pd.to_datetime(existing["Date"]).dt.normalize()
            )

            df = df[
                ~df["Date"].dt.normalize().isin(existing_dates)
            ].copy()

        if df.empty:
            print("저장할 신규 데이터 없음")
            continue

        df.to_sql(
            "stock_prices_all",
            engine,
            if_exists="append",
            index=False
        )

        updated_count += 1
        saved_rows += len(df)

        print(f"신규 저장: {len(df)}건")

    except Exception as e:
        print(f"수집 실패: {e}")
        failed.append({
            "종목코드": ticker,
            "종목명": name,
            "오류": str(e)
        })

    time.sleep(0.5)

# 실패 목록 저장
if failed:
    pd.DataFrame(failed).to_csv(
        "update_failed_stocks.csv",
        index=False,
        encoding="utf-8-sig"
    )

print("\n" + "=" * 60)
print("주가 업데이트 완료")
print(f"업데이트 종목: {updated_count:,}개")
print(f"신규 저장 데이터: {saved_rows:,}건")
print(f"실패 종목: {len(failed):,}개")
print("=" * 60)
