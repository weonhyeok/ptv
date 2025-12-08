"""
LTV + Segment Clustering (1개월 행동만 사용해서 예측/세분화) + Scatter Plot

1) 유저 속성(B feature) 생성
2) 0~5개월 결제 데이터 시뮬레이션 (transaction level)
3) user-level 모델링 데이터 생성:
   - 6개월 실제 LTV (0~5개월 누적 amount) = LTV_6m
   - 첫 달(0개월) 결제 특성 (예측용 feature)
   - 6개월 behavior summary는 참고용
4) LightGBM으로 1개월 정보만 가지고 LTV_6m 예측
   → 전체 유저에 대해 LTV_6m_pred 컬럼 생성
5) KMeans로 segment clustering:
   - 입력 feature: LTV_6m_pred + 1개월 행동 feature들
6) 세그먼트별 실제 vs 예측 LTV scatter plot
"""

import numpy as np
import pandas as pd
import lightgbm as lgb

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

import matplotlib.pyplot as plt
import seaborn as sns


# ---------------------------------------------------
# 1. 유저 단위 기본 속성(B feature) 생성
# ---------------------------------------------------

def generate_user_features(n_users: int, random_state: int = 42) -> pd.DataFrame:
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

    # latent spend_score (시뮬레이션용)
    spend_score = (
        0.3 * df_users["MBTI_E"] +
        0.2 * df_users["MBTI_N"] +
        0.1 * df_users["MBTI_F"] +
        0.1 * df_users["MBTI_J"] +
        0.0005 * df_users["intro_len"] +
        0.01 * (2005 - df_users["birthyear"])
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
    rng = np.random.default_rng(random_state)
    rows = []

    for _, row in df_users.iterrows():
        user_id = row["user_id"]
        base_lambda = 0.3 + row["spend_score"] * 0.1  # 결제 빈도
        base_spend = 10 + row["spend_score"] * 5      # 결제 금액 수준

        for m in range(n_months):  # month = 0~5
            n_tx = rng.poisson(lam=max(base_lambda, 0.05))
            if n_tx == 0:
                continue

            for _ in range(n_tx):
                product_id = rng.integers(0, n_products)
                amount = np.maximum(
                    rng.lognormal(mean=np.log(max(base_spend, 1.0)), sigma=0.5),
                    1.0
                )
                rows.append([user_id, m, product_id, amount])

    df_payments = pd.DataFrame(rows, columns=["user_id", "month", "product_id", "amount"])
    return df_payments


# ---------------------------------------------------
# 3. 모델링용 feature + target 생성
# ---------------------------------------------------

def build_features_and_target(
    df_users: pd.DataFrame,
    df_payments: pd.DataFrame,
    n_months: int = 6
) -> pd.DataFrame:
    """
    - LTV_6m: 0~(n_months-1) 월까지의 누적 결제액 (실제값 / 정답)
    - 첫 달(0개월) 결제 특성: 예측/세그멘테이션에 사용하는 행동 feature
    - 6개월 behavior summary는 참고용 (원하면 나중에 모델에 추가 가능)
    """

    # ---- (1) 유저별 6개월 LTV (실제값) ----
    df_ltv = (
        df_payments
        .groupby("user_id", as_index=False)["amount"]
        .sum()
        .rename(columns={"amount": "LTV_6m"})
    )

    # ---- (2) 첫 달(0개월) 결제 특성 ----
    df_m0 = df_payments[df_payments["month"] == 0]

    df_m0_amount = (
        df_m0.groupby("user_id", as_index=False)["amount"]
        .sum()
        .rename(columns={"amount": "m0_total_amount"})
    )

    df_m0_tx_cnt = (
        df_m0.groupby("user_id", as_index=False)["product_id"]
        .count()
        .rename(columns={"product_id": "m0_num_tx"})
    )

    df_m0_prod_cnt = (
        df_m0.groupby("user_id", as_index=False)["product_id"]
        .nunique()
        .rename(columns={"product_id": "m0_num_distinct_products"})
    )

    if not df_m0.empty:
        high_price_threshold = df_m0["amount"].quantile(0.8)
        df_m0_high = (
            df_m0.assign(high_price_item=lambda x: (x["amount"] >= high_price_threshold).astype(int))
            .groupby("user_id", as_index=False)["high_price_item"]
            .max()
            .rename(columns={"high_price_item": "m0_any_high_price"})
        )
    else:
        df_m0_high = pd.DataFrame(columns=["user_id", "m0_any_high_price"])

    # ---- (3) 6개월 behavior summary (참고용 / 평가용) ----
    df_tx6 = (
        df_payments.groupby("user_id", as_index=False)["product_id"]
        .count()
        .rename(columns={"product_id": "tx_count_6m"})
    )

    df_active_months = (
        df_payments.groupby("user_id", as_index=False)["month"]
        .nunique()
        .rename(columns={"month": "active_months_6m"})
    )

    df_early3 = (
        df_payments[df_payments["month"] < 3]
        .groupby("user_id", as_index=False)["amount"]
        .sum()
        .rename(columns={"amount": "early_3m_total"})
    )

    # ---- (4) merge (유저는 drop하지 않음) ----
    df_features = df_users.copy()

    to_merge = [
        df_ltv,
        df_m0_amount, df_m0_tx_cnt, df_m0_prod_cnt, df_m0_high,
        df_tx6, df_active_months, df_early3
    ]
    for tmp in to_merge:
        df_features = df_features.merge(tmp, on="user_id", how="left")

    fill_zero_cols = [
        "LTV_6m",
        "m0_total_amount", "m0_num_tx", "m0_num_distinct_products", "m0_any_high_price",
        "tx_count_6m", "active_months_6m", "early_3m_total"
    ]
    df_features[fill_zero_cols] = df_features[fill_zero_cols].fillna(0)

    # (참고) avg_amount_6m
    df_features["avg_amount_6m"] = 0.0
    nonzero_mask = df_features["tx_count_6m"] > 0
    df_features.loc[nonzero_mask, "avg_amount_6m"] = (
        df_features.loc[nonzero_mask, "LTV_6m"] / df_features.loc[nonzero_mask, "tx_count_6m"]
    )

    return df_features


# ---------------------------------------------------
# 4. LTV 예측 모델 (1개월 정보로 LTV_6m 예측) + 전체 유저 예측값 생성
# ---------------------------------------------------

def train_ltv_model_1month(df: pd.DataFrame):
    """
    - 입력: build_features_and_target() 결과 DataFrame
    - target: LTV_6m (실제 6개월 누적 LTV)
    - feature: B feature + 첫 달(0개월) 행동 feature만 사용
    - output:
        * 평가 지표 출력
        * df["LTV_6m_pred"] 컬럼 추가 (1개월 정보만 이용한 예측값)
        * 최종 LightGBM 모델 반환
    """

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

    # ---- (1) train/test split 후 성능 평가용 모델 ----
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model_eval = lgb.LGBMRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=-1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )
    model_eval.fit(X_train, y_train)

    y_pred_test = model_eval.predict(X_test)
    mse = mean_squared_error(y_test, y_pred_test)
    rmse = mse ** 0.5
    r2 = r2_score(y_test, y_pred_test)

    print("=== LTV_6m LightGBM Model Performance (1-month features only) ===")
    print(f"MSE : {mse:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R^2 : {r2:.4f}")
    print()

    importances = pd.Series(model_eval.feature_importances_, index=feature_cols)
    importances = importances.sort_values(ascending=False)
    print("Feature Importances (eval model):")
    print(importances)
    print()

    # ---- (2) 전체 유저에 대해 예측값 생성용 모델 (full data로 다시 학습) ----
    model_full = lgb.LGBMRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=-1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )
    model_full.fit(X, y)
    y_pred_full = model_full.predict(X)

    df_with_pred = df.copy()
    df_with_pred["LTV_6m_pred"] = y_pred_full

    return model_full, df_with_pred


# ---------------------------------------------------
# 5. Segment Clustering (예측 LTV + 1개월 행동 기반)
# ---------------------------------------------------

def run_segmentation_from_pred(df: pd.DataFrame, n_clusters: int = 4) -> pd.DataFrame:
    """
    1개월 정보만 이용해 예측한 LTV_6m_pred와
    1개월 행동 feature를 사용해서 KMeans 세그멘테이션.

    사용 feature:
        - LTV_6m_pred
        - m0_total_amount
        - m0_num_tx
        - m0_num_distinct_products
        - m0_any_high_price
    """

    seg_cols = [
        "LTV_6m_pred",
        "m0_total_amount",
        "m0_num_tx",
        "m0_num_distinct_products",
        "m0_any_high_price"
    ]

    X_seg = df[seg_cols].copy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_seg)

    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10
    )
    seg_labels = kmeans.fit_predict(X_scaled)

    df_seg = df.copy()
    df_seg["segment_1m_pred"] = seg_labels

    print("=== Segment Size (using predicted LTV + 1m behavior) ===")
    print(df_seg["segment_1m_pred"].value_counts().sort_index())
    print()

    print("=== Segment-wise Mean (predicted & true LTV, behavior) ===")
    print(
        df_seg.groupby("segment_1m_pred")[
            ["LTV_6m_pred", "LTV_6m",
             "m0_total_amount", "m0_num_tx",
             "m0_num_distinct_products", "m0_any_high_price"]
        ].mean().round(2)
    )
    print()

    return df_seg


# ---------------------------------------------------
# 6. 세그먼트별 True vs Pred LTV scatter plot
# ---------------------------------------------------

def plot_segment_scatter(df: pd.DataFrame, seg_col: str = "segment_1m_pred"):
    """
    각 세그먼트별 실제 LTV vs 예측 LTV scatter plot
    x축: True LTV_6m
    y축: Predicted LTV_6m_pred
    """
    segments = sorted(df[seg_col].unique())
    n_seg = len(segments)

    # 2x2 레이아웃 가정 (최대 4세그먼트 기준)
    plt.figure(figsize=(14, 10))

    for i, seg in enumerate(segments):
        plt.subplot(2, 2, i+1)
        sub = df[df[seg_col] == seg]

        sns.scatterplot(
            x=sub["LTV_6m"],
            y=sub["LTV_6m_pred"],
            alpha=0.5
        )

        max_val = max(sub["LTV_6m"].max(), sub["LTV_6m_pred"].max())
        plt.plot([0, max_val], [0, max_val], "r--", linewidth=1)

        plt.title(f"Segment {seg}: True vs Pred LTV")
        plt.xlabel("True LTV_6m")
        plt.ylabel("Predicted LTV_6m")

    plt.tight_layout()
    plt.show()


# ---------------------------------------------------
# 7. 메인 실행부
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

    # 3) 모델링용 user-level 데이터 생성 (실제 LTV + 1개월 행동 포함)
    df_model = build_features_and_target(df_users, df_payments, n_months=6)
    print("Modeling Data sample:")
    print(df_model.head(), "\n")

    print("Total users in modeling data:", df_model["user_id"].nunique(), "\n")

    # 4) 1개월 정보로 LTV_6m 예측 + 예측값 컬럼 생성
    model_ltv, df_with_pred = train_ltv_model_1month(df_model)

    # 5) 예측 LTV + 1개월 행동 기반 세그멘테이션
    df_with_segments = run_segmentation_from_pred(df_with_pred, n_clusters=4)

    print("Sample of users with segments (using predicted LTV):")
    print(
        df_with_segments[[
            "user_id", "LTV_6m", "LTV_6m_pred",
            "m0_total_amount", "m0_num_tx",
            "segment_1m_pred"
        ]].head()
    )

    # 6) 세그먼트별 True vs Pred LTV scatter plot
    plot_segment_scatter(df_with_segments)




print("LTV_6m mean:", df_model["LTV_6m"].mean())
print("LTV_6m std :", df_model["LTV_6m"].std())

print("Mean LTV (true):", df_with_pred["LTV_6m"].mean())
print("RMSE / mean:", 23 / df_with_pred["LTV_6m"].mean())