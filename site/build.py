# -*- coding: utf-8 -*-
"""把仓库内已生成的图表与指标打包成单页静态展示站（site/index.html）。

运行：在仓库根目录执行  python site/build.py
图片经 jsDelivr CDN 引用仓库 main 分支 figures/ 下的 PNG。
"""
import os
import html

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")

CDN = "https://cdn.jsdelivr.net/gh/zhixv003/telco-customer-churn-prediction@main/figures"


def img_uri(name):
    return f"{CDN}/{name}"


# 指标口径与仓库 cv_metrics.csv / test_metrics.csv 一致
CV = [
    ("逻辑回归", 0.8459, 0.6287, 0.8013, 0.5176),
    ("决策树", 0.8275, 0.6152, 0.7773, 0.5097),
    ("随机森林", 0.8223, 0.6024, 0.6462, 0.5645),
    ("梯度提升树", 0.8478, 0.5907, 0.5344, 0.6608),
]
TEST = [
    ("逻辑回归", 0.8414, 0.7374, 0.5034, 0.7834, 0.6130, False),
    ("决策树", 0.8323, 0.7551, 0.5269, 0.7594, 0.6221, False),
    ("随机森林", 0.8216, 0.7686, 0.5561, 0.6364, 0.5935, False),
    ("梯度提升树", 0.8434, 0.8062, 0.6735, 0.5241, 0.5895, True),
]
TRAITS = [
    ("逻辑回归 LR", "线性模型，可解释性最强：系数正负直接对应特征推高 / 拉低流失的方向；训练快、稳定。", "基线对照", "表达不了非线性关系与复杂特征交互。"),
    ("决策树 DT", "单棵规则树，判定逻辑可翻译成业务 if-else，可读性好。", "直观展示判定依据", "容易过拟合、方差大，对数据扰动敏感。"),
    ("随机森林 RF", "多棵树 bagging 投票取平均，降方差、抗过拟合，对量纲和噪声不敏感。", "稳健的集成对照", "模型体积大、推断偏慢，解释性弱于单树。"),
    ("梯度提升树 GBDT", "串行逐棵拟合残差，表格数据上精度通常最高，特征利用充分。", "本课题最优模型", "对超参数更敏感，训练比随机森林慢。"),
]

FIG1 = img_uri("fig1_churn_distribution.png")
FIG2 = img_uri("fig2_categorical_churn.png")
FIG3 = img_uri("fig3_numeric_distribution.png")
FIG4 = img_uri("fig4_roc_compare.png")
FIG5 = img_uri("fig5_confusion_matrix_best.png")
FIG6 = img_uri("fig6_feature_importance_best.png")


def cv_rows():
    out = []
    for name, auc, f1, rec, prec in CV:
        out.append(
            f"<tr><td class='m'>{name}</td><td>{auc:.4f}</td><td>{f1:.4f}</td>"
            f"<td>{rec:.4f}</td><td>{prec:.4f}</td></tr>"
        )
    return "\n".join(out)


def test_rows():
    out = []
    for name, auc, acc, prec, rec, f1, best in TEST:
        badge = "<span class='best'>最优</span>" if best else ""
        cls = " class='best-row'" if best else ""
        out.append(
            f"<tr{cls}><td class='m'>{name} {badge}</td><td><b>{auc:.4f}</b></td>"
            f"<td>{acc:.4f}</td><td>{prec:.4f}</td><td>{rec:.4f}</td><td>{f1:.4f}</td></tr>"
        )
    return "\n".join(out)


def trait_rows():
    out = []
    for name, good, role, weak in TRAITS:
        out.append(
            f"<tr><td class='m'>{html.escape(name)}</td><td>{html.escape(good)}</td>"
            f"<td>{html.escape(role)}</td><td>{html.escape(weak)}</td></tr>"
        )
    return "\n".join(out)


PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>电信客户流失预测 · Telco Customer Churn Prediction</title>
<style>
:root{--bg:#0F131A;--card:#161A23;--line:#2A3140;--txt:#E6EAF0;--sub:#9AA4B2;--accent:#4C9F70;--red:#D9534F;--amber:#E8A13A;}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--txt);font-family:-apple-system,"Segoe UI","Microsoft YaHei",Roboto,sans-serif;line-height:1.65}
.wrap{max-width:1080px;margin:0 auto;padding:0 24px}
header{padding:56px 0 28px;border-bottom:1px solid var(--line)}
h1{font-size:2rem;letter-spacing:.5px}
.sub{color:var(--sub);margin-top:10px;max-width:760px}
.badges{margin-top:16px;display:flex;gap:10px;flex-wrap:wrap}
.badge{border:1px solid var(--line);background:var(--card);border-radius:999px;padding:5px 14px;font-size:.83rem;color:var(--sub)}
nav{position:sticky;top:0;background:rgba(15,19,26,.92);backdrop-filter:blur(8px);border-bottom:1px solid var(--line);z-index:10}
nav .wrap{display:flex;gap:22px;flex-wrap:wrap;padding:12px 24px}
nav a{color:var(--sub);text-decoration:none;font-size:.9rem}
nav a:hover{color:var(--txt)}
section{padding:40px 0;border-bottom:1px solid var(--line)}
h2{font-size:1.35rem;margin-bottom:18px}
h3{font-size:1.02rem;margin:18px 0 10px;color:var(--txt)}
.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:20px;text-align:center}
.card .v{font-size:1.9rem;font-weight:700}
.card .k{color:var(--sub);font-size:.85rem;margin-top:6px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:18px}
.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:18px}
figure{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px}
figure img{width:100%;border-radius:8px;display:block}
figcaption{color:var(--sub);font-size:.83rem;margin-top:10px}
table{width:100%;border-collapse:collapse;font-size:.9rem;background:var(--card);border:1px solid var(--line);border-radius:14px;overflow:hidden}
th,td{padding:11px 14px;border-bottom:1px solid var(--line);text-align:center}
th{color:var(--sub);font-weight:600;font-size:.82rem}
td.m,th:first-child{text-align:left}
tr:last-child td{border-bottom:none}
.best-row{background:rgba(76,159,112,.10)}
.best{background:var(--accent);color:#06210f;border-radius:6px;padding:1px 8px;font-size:.74rem;margin-left:6px}
.note{background:var(--card);border-left:3px solid var(--amber);border-radius:0 12px 12px 0;padding:16px 18px;color:var(--sub);margin-top:18px}
.note b{color:var(--txt)}
ul{margin:8px 0 0 20px;color:var(--sub)}
li{margin:6px 0}
code{background:#0B0E13;border:1px solid var(--line);border-radius:6px;padding:2px 7px;font-size:.85rem;color:#C9D4E3}
.foot{padding:30px 0 50px;color:var(--sub);font-size:.84rem}
.foot table{font-size:.84rem}
a.repo{color:#7FB7FF;text-decoration:none}
@media(max-width:820px){.cards{grid-template-columns:repeat(2,1fr)}.grid2,.grid3{grid-template-columns:1fr}}
</style>
</head>
<body>
<header><div class="wrap">
<h1>电信客户流失预测 · Telco Customer Churn Prediction</h1>
<p class="sub">基于 IBM Telco Customer Churn 公开数据集的客户流失预测课题：数据探查与预处理，对比逻辑回归、决策树、随机森林、梯度提升树四种传统机器学习模型，通过分层 5 折交叉验证与测试集多指标评估，产出 ROC 曲线、混淆矩阵与特征重要性分析。</p>
<div class="badges">
<span class="badge">传统统计机器学习 · scikit-learn</span>
<span class="badge">4 模型对比</span>
<span class="badge">分层 5 折交叉验证</span>
<span class="badge">7043 条客户记录 × 21 列</span>
</div>
</div></header>

<nav><div class="wrap">
<a href="#overview">概览</a><a href="#eda">数据探查</a><a href="#compare">模型对比</a>
<a href="#trait">模型定位</a><a href="#impact">特征归因</a><a href="#app">交互版</a><a href="#license">数据与许可</a>
</div></nav>

<section id="overview"><div class="wrap">
<h2>概览</h2>
<div class="cards">
<div class="card"><div class="v">7043</div><div class="k">客户样本数</div></div>
<div class="card"><div class="v">19</div><div class="k">输入特征数</div></div>
<div class="card"><div class="v">1869</div><div class="k">流失客户数</div></div>
<div class="card"><div class="v">26.5%</div><div class="k">流失占比</div></div>
</div>
<div class="note" style="margin-top:20px">
<b>流程：</b>数据清洗 → 类别独热编码与数值标准化 → 分层 80/20 划分（随机种子 42）→ 四模型训练与 5 折交叉验证 → 测试集多指标评估。
标签 <code>Churn</code>：留存 5174（73.5%），流失 1869（26.5%）。数值特征中位数填充 + 标准化；类别特征众数填充 + 独热编码。
</div>
</div></section>

<section id="eda"><div class="wrap">
<h2>数据探查（EDA）</h2>
<div class="grid3">
<figure><img src="FIG1" alt="标签分布"><figcaption>图 1 · 留存 / 流失标签分布</figcaption></figure>
<figure><img src="FIG2" alt="类别维度流失率"><figcaption>图 2 · 关键类别维度流失率</figcaption></figure>
<figure><img src="FIG3" alt="数值特征分布"><figcaption>图 3 · 数值特征按是否流失分组分布</figcaption></figure>
</div>
</div></section>

<section id="compare"><div class="wrap">
<h2>模型对比</h2>
<h3>交叉验证（训练集，分层 5 折均值）</h3>
<table>
<thead><tr><th>模型</th><th>AUC</th><th>F1</th><th>召回率</th><th>精确率</th></tr></thead>
<tbody>
CVROWS
</tbody></table>
<h3>测试集指标</h3>
<table>
<thead><tr><th>模型</th><th>AUC</th><th>准确率</th><th>精确率</th><th>召回率</th><th>F1</th></tr></thead>
<tbody>
TESTROWS
</tbody></table>
<div class="grid2" style="margin-top:20px">
<figure><img src="FIG4" alt="ROC 曲线对比"><figcaption>图 4 · 四模型 ROC 曲线对比</figcaption></figure>
<figure><img src="FIG5" alt="最优模型混淆矩阵"><figcaption>图 5 · 最优模型（GBDT）混淆矩阵</figcaption></figure>
</div>
<div class="note">按测试集 ROC-AUC，<b>梯度提升树（GBDT）表现最优，AUC = 0.8434</b>。逻辑回归与决策树召回率更高，更偏向"不漏掉高风险客户"；GBDT 精确率更高，更偏向"少打扰留存客户"，可通过调整分类阈值进一步权衡。</div>
</div></section>

<section id="trait"><div class="wrap">
<h2>模型定位与取舍</h2>
<table>
<thead><tr><th>模型</th><th>优点与特点</th><th>定位</th><th>短板 / 取舍</th></tr></thead>
<tbody>
TRAITROWS
</tbody></table>
</div></section>

<section id="impact"><div class="wrap">
<h2>特征归因</h2>
<figure><img src="FIG6" alt="特征重要性"><figcaption>图 6 · 最优模型（GBDT）特征重要性排序</figcaption></figure>
<div class="note"><b>业务观察：</b>高流失倾向客户的典型特征——按月签约、在网时间短、光纤高月费、未购买在线安全 / 技术支持服务、使用电子支票支付。</div>
</div></section>

<section id="app"><div class="wrap">
<h2>在线交互版</h2>
<p style="color:var(--sub)">本站为课题成果静态展示页，图表与指标来自仓库内已训练结果；实时填写客户信息进行推断的交互功能，包含在配套的 Streamlit 应用中。</p>
<h3>本地运行交互应用</h3>
<ul>
<li>在仓库根目录执行：<code>streamlit run streamlit-app/app.py</code></li>
<li>应用含五个页面：概览 · 数据探查 · 模型对比 · 特征归因 · 在线预测。</li>
<li>也可将公开仓库部署到 Streamlit Community Cloud，主入口指定为 <code>streamlit-app/app.py</code>，依赖由 <code>requirements.txt</code> 自动安装。</li>
</ul>
<div class="note">代码仓库：<a class="repo" href="https://github.com/zhixv003/telco-customer-churn-prediction">github.com/zhixv003/telco-customer-churn-prediction</a></div>
</div></section>

<section id="license"><div class="wrap">
<h2>数据来源与许可</h2>
<table>
<thead><tr><th>内容</th><th>许可</th><th>版权归属</th></tr></thead>
<tbody>
<tr><td class="m">本仓库源代码（<code>src/</code>、<code>streamlit-app/</code> 等）</td><td>MIT License</td><td>Copyright © 2026 zhixv003</td></tr>
<tr><td class="m">数据集文件（<code>data/Telco-Customer-Churn.csv</code>）</td><td>Apache License 2.0</td><td>Copyright © IBM</td></tr>
</tbody></table>
<div class="foot" style="border:none;padding-top:18px">
数据集为 IBM Telco Customer Churn，来自 IBM 公开示例项目仓库 <a class="repo" href="https://github.com/IBM/telco-customer-churn-on-icp4d">IBM/telco-customer-churn-on-icp4d</a>，共 7043 条虚构电信客户的匿名样本，仅用于课程作业与非商业研究演示，数据集版权归 IBM 所有。本页面指标口径与仓库 <code>cv_metrics.csv</code>、<code>test_metrics.csv</code> 一致。
</div>
</div></section>
</body></html>
"""

html_out = (PAGE
            .replace("FIG1", FIG1).replace("FIG2", FIG2).replace("FIG3", FIG3)
            .replace("FIG4", FIG4).replace("FIG5", FIG5).replace("FIG6", FIG6)
            .replace("CVROWS", cv_rows()).replace("TESTROWS", test_rows())
            .replace("TRAITROWS", trait_rows()))

with open(OUT, "w", encoding="utf-8") as f:
    f.write(html_out)
print("written:", OUT, "bytes:", len(html_out))
