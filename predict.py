# predict.py
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
import os

class Predictor:
    def __init__(self, df):
        self.df = df

    def add_features(self, df):
        df = df.sort_values(["user_id", "year", "month"])
        df["prev_retention"] = df.groupby("user_id")["retention"].shift(1)
        df["prev_membership"] = df.groupby("user_id")["membership"].shift(1)
        df["prev_rev"] = df.groupby("user_id")["rev"].shift(1)

        # NaN은 첫 달 데이터 때문에 발생 → 0으로 채우기
        df = df.fillna({
            "prev_retention": 0,
            "prev_membership": 0,
            "prev_rev": 0
        })
        return df

    def train_lightgbm(self, target):
        df = self.add_features(self.df)

        X = df[["prev_retention", "prev_membership", "prev_rev", 
                "MBTI_E","MBTI_N","MBTI_F","MBTI_J",
                "intro_len","birthyear","religion","smoke","drink","first_match_days"]]
        y = df[target]

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        model = lgb.LGBMRegressor() if target == "rev" else lgb.LGBMClassifier()
        model.fit(X_train, y_train)

        print(f"{target} model training complete!\n")

        # 모델 평가
        if target in ["retention", "membership"]:
            self.evaluate_classification(model, X_test, y_test, target_name=target)
        else:
            self.evaluate_regression(model, X_test, y_test, target_name=target)

        # 데이터 분포 시각화
        self.visualize_distribution(df, target)
        return model

    def evaluate_classification(self, model, X_test, y_test, target_name="target"):
        y_pred = model.predict(X_test)
        
        # 정확도
        acc = accuracy_score(y_test, y_pred)
        print(f"{target_name} 정확도(Accuracy): {acc:.4f}")
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        print(f"{target_name} Confusion Matrix:\n{cm}\n")
        
        # 자세한 분류 보고서
        print(f"{target_name} Classification Report:\n{classification_report(y_test, y_pred)}")
        
        # Positive / Negative 예측 비율
        positives = sum(y_pred == 1)
        negatives = sum(y_pred == 0)
        print(f"{target_name} 예측 Positive/Negative: {positives}/{negatives}\n")

    def evaluate_regression(self, model, X_test, y_test, target_name="rev"):
        y_pred = model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        rmse = mse ** 0.5
        r2 = r2_score(y_test, y_pred)
        
        print(f"{target_name} MSE: {mse:.4f}, RMSE: {rmse:.4f}, R^2: {r2:.4f}")
        
        # 분포 시각화
        plt.figure(figsize=(8,5))
        sns.histplot(y_test, color='blue', label='Real Value', kde=True, stat="density")
        sns.histplot(y_pred, color='red', label='Predicted Value', kde=True, stat="density", alpha=0.6)
        plt.title(f"{target_name} Real vs Predicted Distribution")
        plt.legend()
        
        # PNG로 저장
        filename = f"{target_name}_prediction_distribution.png"
        plt.savefig(filename, bbox_inches="tight")
        plt.show()
        print(f"{filename} saved in current folder.\n")

    def visualize_distribution(self, df, target):
        """
        retention / membership / rev 분포와 학습 데이터 요약표 시각화
        """
        plt.figure(figsize=(12, 5))
        if target in ["retention", "membership"]:
            sns.countplot(x=target, data=df)
            plt.title(f"{target} Distribution")
        else:
            sns.histplot(df[target], bins=30, kde=True)
            plt.title(f"{target} Distribution")

        # PNG로 저장
        filename = f"{target}_distribution.png"
        plt.savefig(filename, bbox_inches="tight")
        plt.show()
        print(f"{filename} saved in current folder.\n")

        # 요약표 출력
        print(f"\n=== {target} Summary ===")
        print(df[target].describe())
        if target in ["retention", "membership"]:
            counts = df[target].value_counts()
            print(f"\nCounts:\n{counts}\n")
