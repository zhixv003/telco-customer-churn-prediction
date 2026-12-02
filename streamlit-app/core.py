# -*- coding: utf-8 -*-
"""核心建模层：数据加载、预处理 Pipeline、四模型训练、指标计算与特征归因。

本模块不依赖 Streamlit，可独立运行与测试；展示层在 app.py 中通过缓存调用。
"""
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve,
)

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_COLS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]
TARGET = "Churn"
ID_COL = "customerID"

# 表单下拉选项（与数据集取值对齐）
OPTIONS = {
    "gender": ["Female", "Male"],
    "SeniorCitizen": [0, 1],
    "Partner": ["Yes", "No"],
    "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["Yes", "No", "No internet service"],
    "OnlineBackup": ["Yes", "No", "No internet service"],
    "DeviceProtection": ["Yes", "No", "No internet service"],
    "TechSupport": ["Yes", "No", "No internet service"],
    "StreamingTV": ["Yes", "No", "No internet service"],
    "StreamingMovies": ["Yes", "No", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)",
    ],
}

MODEL_LABELS = {
    "LogisticRegression": "逻辑回归",
    "DecisionTree": "决策树",
    "RandomForest": "随机森林",
    "GradientBoosting": "梯度提升树",
}


def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df


def split_data(df: pd.DataFrame):
    y = (df[TARGET] == "Yes").astype(int).to_numpy()
    X = df.drop(columns=[TARGET, ID_COL])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y,
    )
    return X_train, X_test, y_train, y_test


def _preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, NUMERIC_COLS),
        ("cat", cat_pipe, CATEGORICAL_COLS),
    ])


def _build_models() -> dict:
    common = {"random_state": RANDOM_STATE}
    return {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "DecisionTree": DecisionTreeClassifier(max_depth=5, class_weight="balanced", **common),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", n_jobs=-1, **common),
        "GradientBoosting": GradientBoostingClassifier(**common),
    }


def fit_models(X_train, y_train, X_test, y_test) -> dict:
    """训练四模型，返回每个模型的 Pipeline、测试集指标、交叉验证指标与 ROC 数据。"""
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"auc": "roc_auc", "f1": "f1", "recall": "recall", "precision": "precision"}
    results = {}

    for name, model in _build_models().items():
        pipe = Pipeline([("prep", _preprocessor()), ("model", model)])
        pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)

        cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)

        results[name] = {
            "pipeline": pipe,
            "label": MODEL_LABELS[name],
            "test": {
                "auc": roc_auc_score(y_test, y_proba),
                "accuracy": accuracy_score(y_test, y_pred),
                "precision": precision_score(y_test, y_pred),
                "recall": recall_score(y_test, y_pred),
                "f1": f1_score(y_test, y_pred),
                "cm": confusion_matrix(y_test, y_pred),
            },
            "cv": {
                "auc": cv_res["test_auc"].mean(),
                "f1": cv_res["test_f1"].mean(),
                "recall": cv_res["test_recall"].mean(),
                "precision": cv_res["test_precision"].mean(),
            },
            "roc": {"fpr": fpr, "tpr": tpr, "auc": roc_auc_score(y_test, y_proba)},
        }
    return results


def best_model(results: dict) -> str:
    return max(results, key=lambda k: results[k]["test"]["auc"])


def predict(pipe, row: dict) -> dict:
    """对单条客户记录预测，返回流失概率、分类标签与风险分级。"""
    frame = pd.DataFrame([row])
    proba = float(pipe.predict_proba(frame)[:, 1][0])
    label = int(pipe.predict(frame)[0])
    if proba >= 0.6:
        risk = "高风险"
    elif proba >= 0.4:
        risk = "中风险"
    else:
        risk = "低风险"
    return {"probability": proba, "label": label, "risk": risk}


def _clean_feature_name(name: str) -> str:
    """把预处理后的特征名转为可读形式：去掉前缀，独热后缀转中文。"""
    n = name.replace("num__", "").replace("cat__", "")
    if n.endswith("_No internet service"):
        return n[: -len("_No internet service")] + "（无互联网服务）"
    if n.endswith("_Yes"):
        return n[: -len("_Yes")] + " = 是"
    if n.endswith("_No"):
        return n[: -len("_No")] + " = 否"
    return n


def _clean_feature_name_en(name: str) -> str:
    """预处理后特征名的英文可读形式，用于无中文字体环境下的绘图。"""
    n = name.replace("num__", "").replace("cat__", "")
    n = n.replace("_No internet service", " (no internet)")
    n = n.replace("_Yes", " = Yes").replace("_No", " = No")
    return n


def feature_importance(pipe, model_name: str, top_n: int = 15) -> pd.DataFrame:
    """返回最优模型的特征重要性（线性模型用系数绝对值）。"""
    model = pipe.named_steps["model"]
    prep = pipe.named_steps["prep"]
    feature_names = prep.get_feature_names_out()

    if hasattr(model, "feature_importances_"):
        importance = model.feature_importances_
    else:
        importance = np.abs(model.coef_[0])

    order = np.argsort(importance)[::-1][:top_n]
    return pd.DataFrame({
        "feature": [_clean_feature_name(feature_names[i]) for i in order],
        "feature_en": [_clean_feature_name_en(feature_names[i]) for i in order],
        "importance": importance[order],
    })
