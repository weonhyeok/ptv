import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# Step 1
# 예시 payment 데이터 (실제로는 CSV에서 로드)
# columns: user_id, signup_month, pay_month, amount

np.random.seed(42)

n_users = 3000
df = pd.DataFrame({
    "user_id": np.arange(n_users),
    "signup_month": np.random.choice([6,7,8,9,10,11], n_users, p=[0.15,0.15,0.15,0.15,0.15,0.25])
})

# payment table 생성
rows = []
for _, row in df.iterrows():
    uid = row["user_id"]
    s_month = row["signup_month"]

    # 가입 후 6개월 결제 시뮬레이션
    for offset in range(6):  
        month = s_month + offset
        # Poisson 기반 행동 생성
        tx = np.random.poisson(lam=0.8 - 0.1*offset + 0.05*np.random.randn())
        tx = max(tx, 0)
        for _ in range(tx):
            amount = np.random.lognormal(mean=2.2, sigma=0.5)
            rows.append([uid, s_month, month, amount])

df_pay = pd.DataFrame(rows, columns=["user_id","signup_month","pay_month","amount"])

# Step 2
def build_features_target(df_pay, cohort, horizon=3):
    """
    cohort: 학습 또는 예측에 사용할 signup_month
    horizon: 예측 기간 (3개월 LTV)
    """

    # 해당 cohort 가입자
    df_c = df_pay[df_pay["signup_month"] == cohort]

    # 1) One-month behavioral features (가입월의 payment)
    df_m1 = df_c[df_c["pay_month"] == cohort]
    feat = df_m1.groupby("user_id").agg(
        m1_total_amount=("amount","sum"),
        m1_num_tx=("amount","count")
    ).reset_index()
    
    # feature 없는 유저 처리
    all_users = df_c["user_id"].unique()
    feat = feat.set_index("user_id").reindex(all_users).fillna(0).reset_index()

    # 2) Target: 가입 후 horizon개월 LTV
    df_target = df_c[df_c["pay_month"].between(cohort, cohort + horizon - 1)]
    target = df_target.groupby("user_id")["amount"].sum().reset_index()
    target.columns = ["user_id", f"LTV_{horizon}m"]

    # merge
    df_feat = feat.merge(target, on="user_id", how="left")
    df_feat[f"LTV_{horizon}m"] = df_feat[f"LTV_{horizon}m"].fillna(0)

    return df_feat

# Step 3
train_cohorts = [6, 7, 8]

df_train_list = []
for c in train_cohorts:
    df_feat = build_features_target(df_pay, cohort=c, horizon=3)
    df_feat["signup_month"] = c
    df_train_list.append(df_feat)

df_train = pd.concat(df_train_list, ignore_index=True)

print(df_train.head())

# Step 4
X = df_train[["m1_total_amount", "m1_num_tx"]]
y = df_train["LTV_3m"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = lgb.LGBMRegressor(
    n_estimators=300, 
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8
)
model.fit(X_train, y_train)

# 성능 평가
y_pred = model.predict(X_test)

# 1) 먼저 MSE 계산
mse = mean_squared_error(y_test, y_pred)

# 2) 제곱근을 직접 취해서 RMSE 계산
rmse = mse ** 0.5

print("MSE :", mse)
print("RMSE:", rmse)

# R^2는 그대로 사용 가능
r2 = r2_score(y_test, y_pred)
print("R^2:", r2)


# Step 5
df_test_11 = build_features_target(df_pay, cohort=11, horizon=3)

X_11 = df_test_11[["m1_total_amount", "m1_num_tx"]]
df_test_11["pred_LTV_3m"] = model.predict(X_11)

print(df_test_11.head())


