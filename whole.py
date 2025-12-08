"""
0~6개월 payments 데이터가 있을 때,

(1) 사용자 속성(B features) + 1개월 동안의 payments feature
    -> 6개월 시점 LTV(0~5개월 누적 결제액) 예측

예시용으로 synthetic data(가짜 데이터)를 생성한 뒤,
LightGBM으로 LTV를 예측하는 전체 파이프라인 코드.
"""

import numpy as np
import pandas as pd
import lightgbm as lgb

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# ---------------------------------------------------
# 1. 유저 단위 기본 속성(B feature) 생성
# ---------------------------------------------------

def generate_user_features(n_users: int, random_state: int = 42) -> pd.DataFrame:
    """
    (B)에서 말한 유저 속성 feature를 생성하는 함수
    MBTI_E, MBTI_N, MBTI_F, MBTI_J,
    intro_len, birthyear, religion, smoke, drink, first_match_days
    """
    rng = np.random.default_rng(random_state)

    user_ids = np.arange(n_users)

    df_users = pd.DataFrame({
        "user_id": user_ids,
        "MBTI_E": rng.integers(0, 2, n_users),
        "MBTI_N": rng.integers(0, 2, n_users),
        "MBTI_F": rng.integers(0, 2, n_users),
        "MBTI_J": rng.integers(0, 2, n_users),
        "intro_len": rng.integers(10, 301, n_users),
        "birthyear": rng.integers(1980, 2006, n_users),
        "religion": rng.integers(0, 4, n_users),    # 0~3
        "smoke": rng.integers(1, 4, n_users),       # 1~3
        "drink": rng.integers(1, 4, n_users),       # 1~3
        "first_match_days": rng.integers(1, 31, n_users)
    })

    # 예시로 "소비성향" latent score 하나를 만들어서 결제에 반영
    # (MBTI / intro_len / 연령 등을 적당히 조합)
    # 실제 데이터에서는 이런 latent는 없고, 그냥 observe된 feature만 사용
    spend_score = (
        0.3 * df_users["MBTI_E"] +
        0.2 * df_users["MBTI_N"] +
        0.1 * df_users["MBTI_F"] +
        0.1 * df_users["MBTI_J"] +
        0.0005 * df_users["intro_len"] +
        0.01 * (2005 - df_users["birthyear"])  # 나이가 많을수록 약간 더 소비한다고 가정
    )
    df_users["spend_score"] = spend_score

    return df_users


# ---------------------------------------------------
# 2. 0~5개월 결제 데이터 시뮬레이션
# ---------------------------------------------------

def simulate_payments(
    df_users: pd.DataFrame,
    n_months: int = 6,
    n_products: int = 20,
    random_state: int = 42
) -> pd.DataFrame:
    """
    유저별 0~(n_months-1)월 결제 데이터를 transaction 단위로 시뮬레이션.

    columns:
        user_id, month, product_id, amount
    """
    rng = np.random.default_rng(random_state)
    rows = []

    for _, row in df_users.iterrows():
        user_id = row["user_id"]
        base_lambda = 0.3 + row["spend_score"] * 0.1  # 결제 빈도에 영향을 주는 파라미터
        base_spend = 10 + row["spend_score"] * 5      # 결제 금액 수준

        for m in range(n_months):  # month = 0,1,2,3,4,5 (6개월)
            # 해당 월의 구매 횟수 (포아송 분포)
            n_tx = rng.poisson(lam=max(base_lambda, 0.05))
            if n_tx == 0:
                continue

            for _ in range(n_tx):
                product_id = rng.integers(0, n_products)
                # 금액은 base_spend를 중심으로 log-normal 형태로 가정
                amount = np.maximum(
                    rng.lognormal(mean=np.log(max(base_spend, 1.0)), sigma=0.5),
                    1.0
                )
                rows.append([user_id, m, product_id, amount])

    df_payments = pd.DataFrame(rows, columns=["user_id", "month", "product_id", "amount"])
    return df_payments


# ---------------------------------------------------
# 3. 1개월 동안의 payments feature + 6개월 LTV 타겟 생성
# ---------------------------------------------------

def build_features_and_target(
    df_users: pd.DataFrame,
    df_payments: pd.DataFrame,
    n_months: int = 6
) -> pd.DataFrame:
    """
    - feature:
        * (B) 사용자 속성
        * 가입 후 1개월 동안의 payment 특성
          (여기서는 month=0 기준을 "첫 달"로 가정)
    - target:
        * LTV_6m = 0~(n_months-1) 월까지의 누적 결제액
    """

    # ---- (1) 유저별 6개월 LTV 계산 ----
    df_ltv = (
        df_payments
        .groupby("user_id", as_index=False)["amount"]
        .sum()
        .rename(columns={"amount": "LTV_6m"})
    )

    # ---- (2) 첫 달(0개월) 결제 특성 feature 만들기 ----
    df_m0 = df_payments[df_payments["month"] == 0]

    # 첫 달 총 결제액
    df_m0_amount = (
        df_m0.groupby("user_id", as_index=False)["amount"]
        .sum()
        .rename(columns={"amount": "m0_total_amount"})
    )

    # 첫 달 트랜잭션 수
    df_m0_tx_cnt = (
        df_m0.groupby("user_id", as_index=False)["product_id"]
        .count()
        .rename(columns={"product_id": "m0_num_tx"})
    )

    # 첫 달 구매한 distinct product 수
    df_m0_prod_cnt = (
        df_m0.groupby("user_id", as_index=False)["product_id"]
        .nunique()
        .rename(columns={"product_id": "m0_num_distinct_products"})
    )

    # 첫 달에 "고가 상품" 구매 여부 예시 (product_id 상위 20%를 고가라고 가정)
    if not df_m0.empty:
        high_price_threshold = df_m0["amount"].quantile(0.8)
        df_m0_high = (
            df_m0.assign(high_price_item=lambda x: (x["amount"] >= high_price_threshold).astype(int))
            .groupby("user_id", as_index=False)["high_price_item"]
            .max()
            .rename(columns={"high_price_item": "m0_any_high_price"})
        )
    else:
        # 결제가 하나도 없으면 빈 DF
        df_m0_high = pd.DataFrame(columns=["user_id", "m0_any_high_price"])

    # ---- (3) 결제 없는 유저도 포함하기 위해 outer merge ----
    df_features = df_users.copy()

    for tmp in [df_ltv, df_m0_amount, df_m0_tx_cnt, df_m0_prod_cnt, df_m0_high]:
        df_features = df_features.merge(tmp, on="user_id", how="left")

    # 결제가 전혀 없는 유저에 대해 NaN -> 0
    df_features[["LTV_6m",
                 "m0_total_amount",
                 "m0_num_tx",
                 "m0_num_distinct_products",
                 "m0_any_high_price"]] = df_features[[
                     "LTV_6m",
                     "m0_total_amount",
                     "m0_num_tx",
                     "m0_num_distinct_products",
                     "m0_any_high_price"
                 ]].fillna(0)

    return df_features


# ---------------------------------------------------
# 4. LTV 예측 모델 학습 (LightGBM Regressor)
# ---------------------------------------------------

def train_ltv_model(df: pd.DataFrame):
    """
    입력: build_features_and_target() 결과 DataFrame
    출력: 학습된 LightGBM 모델
    """

    # 사용할 feature 컬럼들 (B + 첫 달 결제 feature)
    feature_cols = [
        "MBTI_E", "MBTI_N", "MBTI_F", "MBTI_J",
        "intro_len", "birthyear", "religion",
        "smoke", "drink", "first_match_days",
        "m0_total_amount", "m0_num_tx",
        "m0_num_distinct_products", "m0_any_high_price"
    ]
    target_col = "LTV_6m"

    X = df[feature_cols]
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = lgb.LGBMRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=-1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )

    model.fit(X_train, y_train)

    # 성능 평가
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    rmse = mse ** 0.5
    r2 = r2_score(y_test, y_pred)

    print("=== LTV_6m LightGBM Model Performance ===")
    print(f"MSE : {mse:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R^2 : {r2:.4f}")
    print()

    # 간단 feature importances 출력
    importances = pd.Series(model.feature_importances_, index=feature_cols)
    importances = importances.sort_values(ascending=False)
    print("Feature Importances:")
    print(importances)

    return model


# ---------------------------------------------------
# 5. 메인 실행부
# ---------------------------------------------------

if __name__ == "__main__":
    # 1) 유저 기본 속성 생성
    df_users = generate_user_features(n_users=5000, random_state=42)
    print("User feature sample:")
    print(df_users.head(), "\n")

    # 2) 0~5개월 결제 데이터 시뮬레이션
    df_payments = simulate_payments(df_users, n_months=6, n_products=20, random_state=42)
    print("Payments sample:")
    print(df_payments.head(), "\n")

    # 3) 첫 달 결제 feature + 6개월 LTV 타겟 생성
    df_model = build_features_and_target(df_users, df_payments, n_months=6)
    print("Modeling Data sample:")
    print(df_model.head(), "\n")

    # 4) LTV 예측 모델 학습
    model_ltv = train_ltv_model(df_model)
