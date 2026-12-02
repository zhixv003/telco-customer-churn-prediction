# -*- coding: utf-8 -*-
"""可视化模块：EDA 图、ROC 对比、混淆矩阵、特征重要性。图内使用英文标签避免中文乱码。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import core

BG = "#0E1117"
AX = "#161A23"
FG = "#E6EAF0"
GRID = "#2A3140"
GREEN = "#4C9F70"
RED = "#D9534F"
BLUE = "#3B7DD8"
ORANGE = "#E8A13A"
PALETTE = [BLUE, ORANGE, GREEN, RED]

EN_LABELS = {
    "LogisticRegression": "Logistic Regression",
    "DecisionTree": "Decision Tree",
    "RandomForest": "Random Forest",
    "GradientBoosting": "Gradient Boosting",
}

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": AX,
    "axes.edgecolor": GRID,
    "axes.labelcolor": FG,
    "xtick.color": FG,
    "ytick.color": FG,
    "text.color": FG,
    "grid.color": GRID,
    "font.size": 10,
})


def _churn_rate(df: pd.DataFrame, col: str) -> pd.Series:
    return df.assign(churn=(df[core.TARGET] == "Yes").astype(int)) \
             .groupby(col)["churn"].mean().sort_values(ascending=False)


def plot_label_distribution(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(5, 4))
    counts = df[core.TARGET].value_counts().reindex(["No", "Yes"])
    bars = ax.bar(["Retained", "Churned"], counts.values, color=[GREEN, RED])
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 60,
                f"{val}\n({val/len(df):.1%})", ha="center", va="center")
    ax.set_title("Churn Distribution")
    ax.set_ylabel("Customers")
    ax.set_ylim(0, max(counts.values) * 1.18)
    fig.tight_layout()
    return fig


def plot_categorical_churn(df: pd.DataFrame):
    cols = ["Contract", "InternetService", "PaymentMethod", "Partner"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, col in zip(axes.ravel(), cols):
        rate = _churn_rate(df, col)
        ax.barh(rate.index, rate.values, color=BLUE)
        for i, v in enumerate(rate.values):
            ax.text(v + 0.01, i, f"{v:.1%}", va="center")
        ax.set_title(f"Churn Rate by {col}")
        ax.set_xlim(0, 1)
        ax.set_xlabel("Churn rate")
    fig.tight_layout()
    return fig


def plot_numeric_distribution(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    churn = df[df[core.TARGET] == "Yes"]
    retain = df[df[core.TARGET] == "No"]
    for ax, col in zip(axes, core.NUMERIC_COLS):
        ax.hist(retain[col], bins=25, alpha=0.55, label="Retained", color=GREEN)
        ax.hist(churn[col], bins=25, alpha=0.55, label="Churned", color=RED)
        ax.set_title(col)
        ax.set_xlabel(col)
        ax.set_ylabel("Customers")
        ax.legend()
    fig.tight_layout()
    return fig


def plot_roc(results: dict):
    fig, ax = plt.subplots(figsize=(6, 5))
    for i, (name, res) in enumerate(results.items()):
        ax.plot(res["roc"]["fpr"], res["roc"]["tpr"],
                color=PALETTE[i % len(PALETTE)],
                label=f"{EN_LABELS.get(name, name)} (AUC={res['test']['auc']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color=GRID, linewidth=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve Comparison")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def plot_confusion_matrix(cm: np.ndarray):
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Retained", "Churned"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Retained", "Churned"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else FG)
    fig.tight_layout()
    return fig


def plot_feature_importance(imp: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(imp["feature_en"][::-1], imp["importance"][::-1], color=BLUE)
    ax.set_title("Top Feature Importance")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    return fig
