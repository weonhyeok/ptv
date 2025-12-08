
# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
from datetime import datetime
import lightgbm as lgb
from sklearn.metrics import mean_squared_error, r2_score

# ------------------------------------------------
# 0. 유틸: month index <-> (year, month) 변환
# ------------------------------------------------
def month_index_to_ym(idx):
    """
    idx: 0,1,2,... 로 가정하지 않고
         예: 2025-06 -> 2025*12 + 6 이런 식의 정수 index 를 year, month 로 변환
    """
    year = idx // 12
    month = idx % 12
    if month == 0:
        month = 12
        year -= 1
    return year, month


def ym_to_month_index(year, month):
    """
    year, month -> 정수 index
    예: (2025, 6) -> 2025*12 + 6
    """
    return year * 12 + month


# ------------------------------------------------
# 1. 결제 데이터 시뮬레이션
# ------------------------------------------------
def simulate_payments(n_users=5000, random_state=42):
    """
    2025-06 ~ 2026-05 기간에 대한 결제 데이터 시뮬레이션.
    각 user는 2025-06 ~ 2025-11 중 한 달에 가입한다고 가정.
    가입 후 최대 9개월까지 결제 발생 가능 (6개월 LTV + 여유).
    """
    rng = np.random.default_rng(random_state)

    # 가입 cohort: 6~11월 (2025년)
    signup_months = rng.choice([6, 7, 8, 9, 10, 11], size=n_users, replace=True)
    signup_years = np.full(n_users, 2025, dtype=int)

    user_df = pd.DataFrame({
        "user_id": np.arange(n_users),
        "signup_year": signup_years,
        "signup_month": signup_months
    })

    rows = []

    for _, row in user_df.iterrows():
        uid = row["user_id"]
        sy = row["signup_year"]
        sm = row["signup_month"]

        # 가입 시점 index
        start_idx = ym_to_month_index(sy, sm)

        # 가입 후 최대 9개월까지 결제 시뮬레이션
        # (예: 11월 가입자는 2026-07까지도 가능하지만, 우리는 6개월 LTV까지만 쓸 것)
        for offset in range(0, 9):
            month_idx = start_idx + offset
            year, month = month_index_to_ym(month_idx)

            # 2025-06 ~ 2026-05 사이만 남기기
            if datetime(year, month, 1) < datetime(2025, 6, 1):
                continue
            if datetime(year, month, 1) > datetime(2026, 5, 31):
                continue

            # 월별 거래 횟수 (Poisson 기반)
            # offset 이 증가할수록 라이트하게 감소하는 형태
            lam = max(0.2, 0.9 - 0.12 * offset + 0.05 * rng.standard_normal())
            n_tx = rng.poisson(lam=lam)
            if n_tx <= 0:
                continue

            for _ in range(n_tx):
                amount = rng.lognormal(mean=2.2, sigma=0.5)  # 개별 트랜잭션 금액
                rows.append([
                    uid,
                    sy,
                    sm,
                    year,
                    month,
                    datetime(year, month, 1),
                    amount
                ])

    df_pay = pd.DataFrame(
        rows,
        columns=[
            "user_id",
            "signup_year",
            "signup_month",
            "tx_year",
            "tx_month",
            "transaction_date",
            "amount"
        ]
    )

    return user_df, df_pay


# ------------------------------------------------
# 2. 특정 cohort의 6개월 LTV 계산
# ------------------------------------------------
def compute_ltv_6m_for_cohort(df_all, cohort_year, cohort_month):
    """
    df_all: 전체 거래 데이터 (각 row = transaction)
    cohort_year, cohort_month: 예) 2025, 6
    반환: 해당 cohort 사용자별 6개월 LTV DataFrame
          columns: [user_id, signup_year, signup_month, LTV_6m]
    """
    cohort_mask = (df_all["signup_year"] == cohort_year) & (df_all["signup_month"] == cohort_month)
    df_cohort = df_all[cohort_mask].copy()

    users = df_cohort["user_id"].unique()
    rows = []

    for uid in users:
        df_u = df_cohort[df_cohort["user_id"] == uid]

        # 가입일 = 해당 유저의 최소 transaction_date (또는 signup_year, signup_month 기반)
        start_date = df_u["transaction_date"].min()
        if pd.isna(start_date):
            # 거래가 전혀 없을 수도 있지만, 이런 경우 LTV=0
            rows.append([uid, cohort_year, cohort_month, 0.0])
            continue

        end_date = start_date + pd.DateOffset(months=6)

        ltv_6m = df_u[df_u["transaction_date"] < end_date]["amount"].sum()
        rows.append([uid, cohort_year, cohort_month, float(ltv_6m)])

    df_ltv = pd.DataFrame(rows, columns=["user_id", "signup_year", "signup_month", "LTV_6m"])
    return df_ltv


# ------------------------------------------------
# 3. 가입 후 1개월 이내 행동 feature 생성
# ------------------------------------------------
def build_1month_features_for_cohort(df_all, cohort_year, cohort_month):
    """
    df_all: 전체 거래 데이터
    cohort_year, cohort_month 에 가입한 유저만 대상으로
    가입 후 1개월 이내 결제 행동 summary feature 생성
    """
    cohort_mask = (df_all["signup_year"] == cohort_year) & (df_all["signup_month"] == cohort_month)
    df_cohort = df_all[cohort_mask].copy()

    users = df_cohort["user_id"].unique()
    rows = []

    for uid in users:
        df_u = df_cohort[df_cohort["user_id"] == uid]
        if df_u.empty:
            # 아주 드문 케이스이지만 방어적으로 처리
            rows.append([uid, cohort_year, cohort_month, 0.0, 0])
            continue

        start_date = df_u["transaction_date"].min()
        end_date = start_date + pd.DateOffset(months=1)

        df_1m = df_u[df_u["transaction_date"] < end_date]
        total_amount = df_1m["amount"].sum()
        num_tx = df_1m.shape[0]

        rows.append([uid, cohort_year, cohort_month, float(total_amount), int(num_tx)])

    df_feat = pd.DataFrame(
        rows,
        columns=[
            "user_id",
            "signup_year",
            "signup_month",
            "m1_total_amount",
            "m1_num_tx"
        ]
    )
    return df_feat


# ------------------------------------------------
# 4. Main: 6월로 학습, 11월로 예측
# ------------------------------------------------
if __name__ == "__main__":
    # 1) 데이터 시뮬레이션
    user_info, df_pay = simulate_payments(n_users=5000, random_state=42)

    print("=== Payments sample ===")
    print(df_pay.head(), "\n")

    # 2) 6월 cohort: 6개월 LTV + 1개월 행동 feature
    cohort_year = 2025
    train_cohort_month = 6
    test_cohort_month = 11

    df_ltv_6 = compute_ltv_6m_for_cohort(df_pay, cohort_year, train_cohort_month)
    df_feat_6 = build_1month_features_for_cohort(df_pay, cohort_year, train_cohort_month)

    df_train = pd.merge(
        df_feat_6,
        df_ltv_6,
        on=["user_id", "signup_year", "signup_month"],
        how="left"
    )

    print("=== Train (6월 cohort) sample ===")
    print(df_train.head(), "\n")

    # 3) 11월 cohort: 6개월 LTV (ground truth) + 1개월 행동 feature
    df_ltv_11 = compute_ltv_6m_for_cohort(df_pay, cohort_year, test_cohort_month)
    df_feat_11 = build_1month_features_for_cohort(df_pay, cohort_year, test_cohort_month)

    df_test = pd.merge(
        df_feat_11,
        df_ltv_11,
        on=["user_id", "signup_year", "signup_month"],
        how="left"
    )

    print("=== Test (11월 cohort) sample ===")
    print(df_test.head(), "\n")

    # 4) LightGBM 회귀 모델 학습: 6월 cohort만 사용
    X_train = df_train[["m1_total_amount", "m1_num_tx"]]
    y_train = df_train["LTV_6m"]

    X_test = df_test[["m1_total_amount", "m1_num_tx"]]
    y_test = df_test["LTV_6m"]

    model = lgb.LGBMRegressor(
        n_estimators=300,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )

    model.fit(X_train, y_train)

    # 5) 11월 cohort에 대한 6개월 LTV 예측
    y_pred_test = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred_test)
    rmse = mse ** 0.5          # squared=False 대신 직접 제곱근
    r2 = r2_score(y_test, y_pred_test)

    print("=== 6월 cohort로 학습 → 11월 cohort 6개월 LTV 예측 성능 ===")
    print(f"MSE : {mse:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R^2 : {r2:.4f}")
    print()

    df_test["pred_LTV_6m"] = y_pred_test

    print("=== 11월 cohort 예측 결과 sample ===")
    print(df_test[[
        "user_id",
        "signup_year",
        "signup_month",
        "m1_total_amount",
        "m1_num_tx",
        "LTV_6m",
        "pred_LTV_6m"
    ]].head())
