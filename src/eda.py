# -*- coding: utf-8 -*-
"""EDA 可视化：标签分布、关键类别流失率、数值特征分布。图内用英文标签避免中文乱码。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config
from data_prep import load_data

plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3

CAT_VIEW = ["Contract", "InternetService", "PaymentMethod", "Partner"]
NUM_VIEW = ["tenure", "MonthlyCharges", "TotalCharges"]


def churn_rate(df: pd.DataFrame, col: str) -> pd.Series:
    return df.assign(churn=(df["Churn"] == "Yes").astype(int)) \
             .groupby(col)["churn"].mean().sort_values(ascending=False)


def plot_label_distribution(df, out):
    fig, ax = plt.subplots(figsize=(5, 4))
    counts = df["Churn"].value_counts().reindex(["No", "Yes"])
    bars = ax.bar(["Retained (No)", "Churned (Yes)"], counts.values,
                  color=["#4C9F70", "#D9534F"])
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 60,
                f"{val}\n({val / len(df):.1%})", ha="center", va="bottom")
    ax.set_title("Churn Distribution")
    ax.set_ylabel("Customers")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_categorical_churn(df, out):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, col in zip(axes.ravel(), CAT_VIEW):
        rate = churn_rate(df, col)
        ax.barh(rate.index, rate.values, color="#3B7DD8")
        for i, v in enumerate(rate.values):
            ax.text(v + 0.01, i, f"{v:.1%}", va="center")
        ax.set_title(f"Churn Rate by {col}")
        ax.set_xlim(0, 1)
        ax.set_xlabel("Churn rate")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_numeric_distribution(df, out):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    churn = df[df["Churn"] == "Yes"]
    retain = df[df["Churn"] == "No"]
    for ax, col in zip(axes, NUM_VIEW):
        ax.hist(retain[col], bins=25, alpha=0.55, label="Retained", color="#4C9F70")
        ax.hist(churn[col], bins=25, alpha=0.55, label="Churned", color="#D9534F")
        ax.set_title(col)
        ax.set_xlabel(col)
        ax.set_ylabel("Customers")
        ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()
    plot_label_distribution(df, config.FIG_DIR / "fig1_churn_distribution.png")
    plot_categorical_churn(df, config.FIG_DIR / "fig2_categorical_churn.png")
    plot_numeric_distribution(df, config.FIG_DIR / "fig3_numeric_distribution.png")
    print("EDA 图已保存到:", config.FIG_DIR)


if __name__ == "__main__":
    main()
