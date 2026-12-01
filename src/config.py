# -*- coding: utf-8 -*-
"""课题全局配置：路径、随机种子、特征分组、交叉验证折数。"""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "Telco-Customer-Churn.csv"
FIG_DIR = ROOT_DIR / "figures"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# 数值特征（进入标准化）
NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]

# 类别特征（进入独热编码）
CATEGORICAL_COLS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]

TARGET = "Churn"
ID_COL = "customerID"
