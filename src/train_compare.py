# -*- coding: utf-8 -*-
"""
传统机器学习多模型对比：逻辑回归 / 决策树 / 随机森林 / 梯度提升树。
流程：交叉验证 -> 测试集评估 -> ROC / 混淆矩阵 / 特征重要性出图。
运行：在 src/ 目录下  python train_compare.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve,
)

import config
from data_prep import prepare

plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3


def build_models() -> dict:
    common = {"random_state": config.RANDOM_STATE}
    return {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "DecisionTree": DecisionTreeClassifier(max_depth=5, class_weight="balanced", **common),
        "RandomForest": RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                              n_jobs=-1, **common),
        "GradientBoosting": GradientBoostingClassifier(**common),
    }


def cross_validate_models(models, X_train, y_train) -> pd.DataFrame:
    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True,
                         random_state=config.RANDOM_STATE)
    scoring = {"auc": "roc_auc", "f1": "f1", "recall": "recall", "precision": "precision"}
    rows = []
    for name, model in models.items():
        res = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        rows.append({
            "model": name,
            "cv_auc_mean": res["test_auc"].mean(),
            "cv_auc_std": res["test_auc"].std(),
            "cv_f1_mean": res["test_f1"].mean(),
            "cv_recall_mean": res["test_recall"].mean(),
            "cv_precision_mean": res["test_precision"].mean(),
        })
    return pd.DataFrame(rows).set_index("model")


def evaluate_test(models, X_train, y_train, X_test, y_test) -> dict:
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        results[name] = {
            "model": model,
            "auc": roc_auc_score(y_test, y_proba),
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred),
            "cm": confusion_matrix(y_test, y_pred),
            "y_proba": y_proba,
        }
    return results


def plot_roc(results, y_test, out):
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, r in results.items():
        fpr, tpr, _ = roc_curve(y_test, r["y_proba"])
        ax.plot(fpr, tpr, label=f"{name} (AUC={r['auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.6)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve Comparison")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(cm, out):
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Retained", "Churned"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Retained", "Churned"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(model, feature_names, out, top_n=15):
    if hasattr(model, "feature_importances_"):
        importance = model.feature_importances_
    else:
        importance = np.abs(model.coef_[0])
    order = np.argsort(importance)[::-1][:top_n]
    names = [feature_names[i] for i in order]
    vals = importance[order]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(names[::-1], vals[::-1], color="#3B7DD8")
    ax.set_title(f"Top {top_n} Feature Importance")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    X_train, X_test, y_train, y_test, feature_names = prepare()

    models = build_models()

    print("=" * 60)
    print("分层 5 折交叉验证结果（训练集）")
    cv_df = cross_validate_models(models, X_train, y_train)
    print(cv_df.round(4).to_string())

    print("\n" + "=" * 60)
    print("测试集评估")
    results = evaluate_test(models, X_train, y_train, X_test, y_test)
    test_df = pd.DataFrame({
        k: {m: round(v[m], 4) for m in ["auc", "accuracy", "precision", "recall", "f1"]}
        for k, v in results.items()
    }).T
    print(test_df.to_string())

    best_name = max(results, key=lambda k: results[k]["auc"])
    best = results[best_name]
    print("\n最优模型（按测试集 ROC-AUC）:", best_name)

    plot_roc(results, y_test, config.FIG_DIR / "fig4_roc_compare.png")
    plot_confusion_matrix(best["cm"], config.FIG_DIR / "fig5_confusion_matrix_best.png")
    plot_feature_importance(best["model"], feature_names,
                            config.FIG_DIR / "fig6_feature_importance_best.png")

    test_df.to_csv(config.ROOT_DIR / "test_metrics.csv")
    cv_df.to_csv(config.ROOT_DIR / "cv_metrics.csv")
    print("\n图与指标表已保存到:", config.FIG_DIR)


if __name__ == "__main__":
    main()
