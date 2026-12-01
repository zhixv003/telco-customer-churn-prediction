# -*- coding: utf-8 -*-
"""训练与仓库口径一致的 GBDT，导出为浏览器端可推理的 JSON，并做复算校验。

复用 streamlit-app/core.py 的预处理与模型定义，保证前端在线预测与仓库结果一致。
产物：
  webapp/assets/model.json       预处理参数 + GBDT 树结构
  webapp/assets/importance.json  最优模型特征重要性（Top 15）
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "streamlit-app"))

import core  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

DATA_PATH = os.path.join(ROOT, "data", "Telco-Customer-Churn.csv")
ASSET_DIR = os.path.join(HERE, "assets")
os.makedirs(ASSET_DIR, exist_ok=True)

df = core.load_data(DATA_PATH)
X_train, X_test, y_train, y_test = core.split_data(df)

pipe = Pipeline([
    ("prep", core._preprocessor()),
    ("model", core._build_models()["GradientBoosting"]),
])
pipe.fit(X_train, y_train)

prep = pipe.named_steps["prep"]
gb = pipe.named_steps["model"]

# ---- 预处理参数 ----
num_pipe = prep.named_transformers_["num"]
num_imp = num_pipe.named_steps["imputer"]
num_sc = num_pipe.named_steps["scaler"]
num_meta = {}
for i, col in enumerate(core.NUMERIC_COLS):
    num_meta[col] = {
        "median": float(num_imp.statistics_[i]),
        "mean": float(num_sc.mean_[i]),
        "scale": float(num_sc.scale_[i]),
    }

cat_pipe = prep.named_transformers_["cat"]
cat_oh = cat_pipe.named_steps["onehot"]
cat_meta = {}
for i, col in enumerate(core.CATEGORICAL_COLS):
    cat_meta[col] = [str(c) for c in cat_oh.categories_[i]]

feature_names = [str(n) for n in prep.get_feature_names_out()]

# ---- GBDT 初始对数几率 ----
try:
    logp = gb.init_.predict_log_proba(X_train[:1])[0]
    init_logodds = float(logp[1] - logp[0])
except Exception:
    pos = int(y_train.sum())
    neg = len(y_train) - pos
    init_logodds = math.log(pos / neg)

trees = []
for k in range(gb.n_estimators_):
    t = gb.estimators_[k, 0].tree_
    trees.append({
        "children_left": t.children_left.tolist(),
        "children_right": t.children_right.tolist(),
        "feature": t.feature.tolist(),
        "threshold": [round(float(v), 6) for v in t.threshold],
        "value": [round(float(v), 6) for v in t.value[:, 0, 0]],
    })

model = {
    "numeric_cols": core.NUMERIC_COLS,
    "categorical_cols": core.CATEGORICAL_COLS,
    "num_meta": num_meta,
    "cat_meta": cat_meta,
    "feature_names": feature_names,
    "gbdt": {
        "init_logodds": init_logodds,
        "learning_rate": float(gb.learning_rate),
        "n_estimators": int(gb.n_estimators_),
        "trees": trees,
    },
}

# ---- 复算校验（与 sklearn predict_proba 对比） ----
def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))

def tree_predict(tree, x):
    node = 0
    while tree["children_left"][node] != -1:
        f = tree["feature"][node]
        if x[f] <= tree["threshold"][node]:
            node = tree["children_left"][node]
        else:
            node = tree["children_right"][node]
    return tree["value"][node]

def preprocess_row(row):
    vec = []
    for col in core.NUMERIC_COLS:
        m = num_meta[col]
        v = row[col]
        if v is None or (isinstance(v, float) and math.isnan(v)):
            v = m["median"]
        vec.append((v - m["mean"]) / m["scale"])
    for col in core.CATEGORICAL_COLS:
        cats = cat_meta[col]
        v = str(row[col])
        onehot = [1.0 if c == v else 0.0 for c in cats]
        if v not in cats:
            onehot = [0.0] * len(cats)
        vec.extend(onehot)
    return vec

def our_proba(row):
    x = preprocess_row(row)
    raw = init_logodds
    for tr in trees:
        raw += gb.learning_rate * tree_predict(tr, x)
    return sigmoid(raw)

sample = X_test.head(300).to_dict("records")
ref = pipe.predict_proba(X_test.head(300))[:, 1]
maxdiff = max(abs(our_proba(r) - float(p)) for r, p in zip(sample, ref))

imp = core.feature_importance(pipe, "GradientBoosting", top_n=15)
importance = [
    {"feature": str(r.feature), "importance": round(float(r.importance), 5)}
    for r in imp.itertuples()
]

with open(os.path.join(ASSET_DIR, "model.json"), "w", encoding="utf-8") as f:
    json.dump(model, f, ensure_ascii=False, separators=(",", ":"))
with open(os.path.join(ASSET_DIR, "importance.json"), "w", encoding="utf-8") as f:
    json.dump(importance, f, ensure_ascii=False, separators=(",", ":"))

print("feature count:", len(feature_names))
print("init_logodds:", init_logodds)
print("trees:", len(trees), "lr:", gb.learning_rate)
print("max abs diff on 300 test rows:", maxdiff)
print("model.json bytes:", os.path.getsize(os.path.join(ASSET_DIR, "model.json")))
print("importance rows:", len(importance))
