# -*- coding: utf-8 -*-
"""
客户流失预测系统（高级版）
- 数据集：IBM Telco Customer Churn（7043 × 21）
- 模型：逻辑回归 / 决策树 / 随机森林 / 梯度提升树，分层 5 折交叉验证 + 测试集评估
- 页面：概览 · 数据探查 · 模型对比 · 特征归因 · 在线预测
运行（仓库根目录下）：streamlit run streamlit-app/app.py
"""
import os
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

import core
import viz

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# 数据文件复用仓库根目录下的 data/，不随子目录重复存放
DATA_PATH = os.path.normpath(os.path.join(BASE_DIR, "..", "data", "Telco-Customer-Churn.csv"))

st.set_page_config(
    page_title="客户流失预测系统",
    page_icon="📊",
    layout="wide",
)

# ---------- 全局样式 ----------
st.markdown("""
<style>
    .stApp { background: #0B0E14; }
    .block-container { padding-top: 1.4rem; max-width: 1240px; }

    h1, h2, h3 { color: #F2F5F9; letter-spacing: 0.2px; }
    h1 { font-weight: 700; }
    .stCaption, .stMarkdown p { color: #B9C2CF; }

    /* 指标卡片 */
    .metric-card {
        background: linear-gradient(160deg, #181D29 0%, #131722 100%);
        border: 1px solid #2A3140; border-radius: 14px;
        padding: 18px 18px; text-align: center;
        box-shadow: 0 4px 16px rgba(0,0,0,0.25);
        transition: border-color .2s ease, transform .2s ease;
    }
    .metric-card:hover { border-color: #3B7DD8; transform: translateY(-2px); }
    .metric-card .v { font-size: 1.9rem; font-weight: 700; color: #E6EAF0; line-height: 1.15; }
    .metric-card .k { color: #9AA4B2; font-size: 0.85rem; margin-top: 6px; }

    /* 风险等级卡片描边 */
    .card-high { border-color: rgba(217,83,79,.55); background: rgba(217,83,79,.10); }
    .card-mid  { border-color: rgba(232,161,58,.55); background: rgba(232,161,58,.10); }
    .card-low  { border-color: rgba(76,159,112,.55); background: rgba(76,159,112,.10); }

    .risk-high { color: #E86A66; }
    .risk-mid  { color: #E8A13A; }
    .risk-low  { color: #4C9F70; }

    /* 侧边栏 */
    section[data-testid="stSidebar"] { background: #0E1219; border-right: 1px solid #1F2632; }
    section[data-testid="stSidebar"] .stRadio > label { color: #D6DDE8; }

    /* 提示条圆角 */
    .stAlert { border-radius: 12px; }

    /* 表单控件间距 */
    .stForm [data-testid="stColumn"] { gap: 0.5rem; }

    /* 首页徽章 */
    .badge {
        display: inline-block; padding: 4px 12px; border-radius: 999px;
        background: rgba(59,125,216,.14); border: 1px solid rgba(59,125,216,.35);
        color: #8FB8EE; font-size: 0.82rem;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="正在加载数据并训练模型…")
def load_models():
    df = core.load_data(DATA_PATH)
    X_train, X_test, y_train, y_test = core.split_data(df)
    results = core.fit_models(X_train, y_train, X_test, y_test)
    return df, results


df, results = load_models()
best_name = core.best_model(results)
best = results[best_name]

# 模型中文名 -> 内部 key 映射，供在线预测自选模型
LABEL_TO_KEY = {res["label"]: k for k, res in results.items()}
MODEL_LABELS = [res["label"] for res in results.values()]

# ---------- 侧边导航 ----------
page = st.sidebar.radio(
    "导航",
    ["概览", "数据探查", "模型对比", "特征归因", "在线预测"],
    index=0,
)
st.sidebar.markdown("---")
st.sidebar.caption("数据集：IBM Telco Customer Churn\n模型：传统机器学习 · scikit-learn")


def metric_card(col, value, label, cls="", card_cls=""):
    with col:
        st.markdown(
            f"<div class='metric-card {card_cls}'><div class='v {cls}'>{value}</div>"
            f"<div class='k'>{label}</div></div>",
            unsafe_allow_html=True,
        )


def show_fig(fig):
    """渲染图表后关闭 figure，避免 matplotlib 对象在多次翻页后累积占用内存。"""
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# ================= 概览 =================
if page == "概览":
    st.title("客户流失预测系统")
    st.caption("基于 IBM Telco Customer Churn 数据集 · 传统机器学习四模型对比与在线推断")
    st.markdown(
        "<div style='display:flex;gap:8px;flex-wrap:wrap;margin:2px 0 14px;'>"
        "<span class='badge'>IBM Telco Churn</span>"
        "<span class='badge'>4 类传统 ML 模型</span>"
        "<span class='badge'>分层 5 折交叉验证</span>"
        "<span class='badge'>在线推断</span></div>",
        unsafe_allow_html=True,
    )
    st.info("填写客户信息后，系统调用已训练模型估计流失概率。预测结果为模型估计，不代表客户一定会流失。")

    n = len(df)
    n_churn = int((df[core.TARGET] == "Yes").sum())
    c1, c2, c3, c4 = st.columns(4)
    metric_card(c1, f"{n}", "客户样本数")
    metric_card(c2, f"{len(core.NUMERIC_COLS) + len(core.CATEGORICAL_COLS)}", "输入特征数")
    metric_card(c3, f"{n_churn}", "流失客户数")
    metric_card(c4, f"{n_churn/n:.1%}", "流失占比")

    st.subheader("项目说明")
    st.write(
        "本系统面向电信客户流失场景：依据客户的基本属性、订购服务与付费信息，"
        "预测其是否存在流失倾向。流程为数据清洗 → 类别独热编码与数值标准化 → "
        "分层 80/20 划分 → 四模型训练与 5 折交叉验证 → 测试集多指标评估。"
    )

    st.subheader("字段字典")
    field_desc = pd.DataFrame({
        "字段": core.NUMERIC_COLS + core.CATEGORICAL_COLS,
        "含义": [
            "在网时长（月）", "月费用（美元）", "累计费用（美元）",
            "性别", "是否老年客户", "是否有伴侣", "是否有家属",
            "是否开通电话服务", "多线路服务", "互联网服务类型",
            "在线安全服务", "在线备份服务", "设备保护服务", "技术支持服务",
            "电视流媒体", "电影流媒体", "合同类型", "是否电子账单", "支付方式",
        ],
    })
    st.dataframe(field_desc, hide_index=True, use_container_width=True)

# ================= 数据探查 =================
elif page == "数据探查":
    st.title("数据探查（EDA）")
    st.write("观察标签分布、关键类别维度的流失率，以及数值特征在留存/流失两组间的差异。")

    st.subheader("标签分布")
    show_fig(viz.plot_label_distribution(df))

    st.subheader("关键类别维度流失率")
    show_fig(viz.plot_categorical_churn(df))

    st.subheader("数值特征分布（按是否流失分组）")
    show_fig(viz.plot_numeric_distribution(df))

# ================= 模型对比 =================
elif page == "模型对比":
    st.title("模型对比")
    st.write("四模型在训练集做分层 5 折交叉验证，在留出测试集计算以下指标。")

    # 交叉验证表
    st.subheader("交叉验证（训练集，均值）")
    cv_rows = []
    for name, res in results.items():
        cv_rows.append({
            "模型": res["label"],
            "AUC": round(res["cv"]["auc"], 4),
            "F1": round(res["cv"]["f1"], 4),
            "召回率": round(res["cv"]["recall"], 4),
            "精确率": round(res["cv"]["precision"], 4),
        })
    st.dataframe(pd.DataFrame(cv_rows), hide_index=True, use_container_width=True)

    # 测试集指标表
    st.subheader("测试集指标")
    te_rows = []
    for name, res in results.items():
        t = res["test"]
        te_rows.append({
            "模型": res["label"],
            "AUC": round(t["auc"], 4),
            "准确率": round(t["accuracy"], 4),
            "精确率": round(t["precision"], 4),
            "召回率": round(t["recall"], 4),
            "F1": round(t["f1"], 4),
        })
    te_df = pd.DataFrame(te_rows)
    st.dataframe(te_df, hide_index=True, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("ROC 曲线对比")
        show_fig(viz.plot_roc(results))
    with col_b:
        st.subheader(f"最优模型混淆矩阵 · {best['label']}")
        show_fig(viz.plot_confusion_matrix(best["test"]["cm"]))

    st.caption(f"最优模型（按测试集 ROC-AUC）：{best['label']}，AUC={best['test']['auc']:.4f}。")

# ================= 特征归因 =================
elif page == "特征归因":
    st.title("特征归因")
    st.write(f"基于最优模型 **{best['label']}** 的特征重要性排序（线性模型取系数绝对值）。")
    imp = core.feature_importance(best["pipeline"], best_name, top_n=15)
    show_fig(viz.plot_feature_importance(imp))
    st.dataframe(imp[["feature", "importance"]], hide_index=True, use_container_width=True)

# ================= 在线预测 =================
elif page == "在线预测":
    st.title("在线预测")
    st.write("选择预测模型并填写客户信息，估计流失概率与风险等级；可切换模型对比同一客户上的结果。")

    with st.form("predict_form"):
        sel_col, _ = st.columns([1, 2])
        with sel_col:
            selected_label = st.selectbox(
                "选择预测模型",
                MODEL_LABELS,
                index=MODEL_LABELS.index(best["label"]),
                help="默认按测试集 AUC 最优的梯度提升树；可切换其余模型对照。",
            )
        c1, c2, c3 = st.columns(3)
        with c1:
            gender = st.selectbox("性别", core.OPTIONS["gender"])
            senior = st.selectbox("是否老年客户", [0, 1], format_func=lambda x: "是" if x == 1 else "否")
            partner = st.selectbox("是否有伴侣", core.OPTIONS["Partner"])
            dependents = st.selectbox("是否有家属", core.OPTIONS["Dependents"])
            phone = st.selectbox("是否开通电话服务", core.OPTIONS["PhoneService"])
            multiple = st.selectbox("多线路服务", core.OPTIONS["MultipleLines"])
        with c2:
            internet = st.selectbox("互联网服务", core.OPTIONS["InternetService"])
            online_sec = st.selectbox("在线安全服务", core.OPTIONS["OnlineSecurity"])
            online_bak = st.selectbox("在线备份服务", core.OPTIONS["OnlineBackup"])
            device = st.selectbox("设备保护服务", core.OPTIONS["DeviceProtection"])
            tech = st.selectbox("技术支持服务", core.OPTIONS["TechSupport"])
            tv = st.selectbox("电视流媒体", core.OPTIONS["StreamingTV"])
            movies = st.selectbox("电影流媒体", core.OPTIONS["StreamingMovies"])
        with c3:
            contract = st.selectbox("合同类型", core.OPTIONS["Contract"])
            paperless = st.selectbox("是否电子账单", core.OPTIONS["PaperlessBilling"])
            payment = st.selectbox("支付方式", core.OPTIONS["PaymentMethod"])
            tenure = st.slider("在网时长（月）", 0, 72, 12)
            monthly = st.number_input("月费用（美元）", 0.0, 150.0, 70.0, step=5.0)
            total = st.number_input("累计费用（美元）", 0.0, 9000.0, 840.0, step=20.0)

        threshold = st.slider("分类阈值", 0.1, 0.9, 0.5, 0.05,
                              help="概率高于该阈值判定为流失；调低更敏感、调高更保守。")
        submitted = st.form_submit_button("运行模型预测")

    if submitted:
        row = {
            "gender": gender, "SeniorCitizen": senior, "Partner": partner,
            "Dependents": dependents, "PhoneService": phone, "MultipleLines": multiple,
            "InternetService": internet, "OnlineSecurity": online_sec,
            "OnlineBackup": online_bak, "DeviceProtection": device, "TechSupport": tech,
            "StreamingTV": tv, "StreamingMovies": movies, "Contract": contract,
            "PaperlessBilling": paperless, "PaymentMethod": payment,
            "tenure": tenure, "MonthlyCharges": monthly, "TotalCharges": total,
        }
        sel_key = LABEL_TO_KEY[selected_label]
        sel_res = results[sel_key]
        out = core.predict(sel_res["pipeline"], row)
        proba = out["probability"]
        label = 1 if proba >= threshold else 0
        risk = "高风险" if proba >= 0.6 else ("中风险" if proba >= 0.4 else "低风险")
        risk_cls = {"高风险": "risk-high", "中风险": "risk-mid", "低风险": "risk-low"}[risk]
        card_cls = {"高风险": "card-high", "中风险": "card-mid", "低风险": "card-low"}[risk]

        r1, r2, r3 = st.columns(3)
        metric_card(r1, f"{proba:.1%}", "模型估计流失概率")
        metric_card(r2, "流失" if label else "留存", "模型分类结果")
        metric_card(r3, risk, "风险等级", risk_cls, card_cls)

        t = sel_res["test"]
        st.caption(
            f"当前模型：{sel_res['label']}（测试集 AUC={t['auc']:.4f}，F1={t['f1']:.4f}）；"
            f"概率来自 predict_proba，分类结果按阈值 {threshold:.2f} 判定。"
        )

        if label:
            st.warning("模型判定该客户为流失倾向，建议优先纳入挽留名单，结合套餐与服务体验跟进。")
        else:
            st.success("模型暂未将该客户判定为流失，仍建议持续关注其使用活跃度与费用变化。")
