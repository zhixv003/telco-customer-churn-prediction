# -*- coding: utf-8 -*-
"""数据准备：加载、清洗、编码、标准化、分层划分，返回 numpy 数组供模型训练使用。"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

import config


def load_data() -> pd.DataFrame:
    df = pd.read_csv(config.DATA_PATH)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df


def prepare():
    """
    返回 X_train, X_test, y_train, y_test, feature_names。
    预处理在训练集上 fit、再应用到测试集，避免数据泄漏。
    标签：Churn == 'Yes' -> 1（流失），否则 0（留存）。
    """
    df = load_data()
    y = (df[config.TARGET] == "Yes").astype(int).to_numpy()
    X = df.drop(columns=[config.TARGET, config.ID_COL])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE, stratify=y,
    )

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, config.NUMERIC_COLS),
        ("cat", cat_pipe, config.CATEGORICAL_COLS),
    ])

    X_train = preprocessor.fit_transform(X_train).astype("float32")
    X_test = preprocessor.transform(X_test).astype("float32")
    feature_names = preprocessor.get_feature_names_out()

    return (
        X_train, X_test,
        y_train.astype("int64"), y_test.astype("int64"),
        feature_names,
    )


if __name__ == "__main__":
    X_tr, X_te, y_tr, y_te, names = prepare()
    print(f"训练集 {X_tr.shape}，测试集 {X_te.shape}，特征数 {len(names)}")
    print("训练集流失占比:", round(y_tr.mean(), 4))
    print("测试集流失占比:", round(y_te.mean(), 4))
