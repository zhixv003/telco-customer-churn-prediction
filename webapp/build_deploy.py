# -*- coding: utf-8 -*-
"""生成用于公开静态托管的外链模型版本 webapp/deploy.html。

与 build.py 产出的内嵌模型 index.html 区别：
- 模型结构与特征重要性不在页面内联，而是运行时从 jsDelivr CDN 拉取；
- 页面本体更小，便于部署到纯静态托管；
- 本地双击打开请使用 index.html（内嵌模型）。
重新生成：在仓库根目录执行  python webapp/build_deploy.py
"""
import csv
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

CDN_FIG = "https://cdn.jsdelivr.net/gh/zhixv003/telco-customer-churn-prediction@main/figures"
ASSET_CDN = "https://cdn.jsdelivr.net/gh/zhixv003/telco-customer-churn-prediction@main/webapp/assets"


def read_csv(name):
    with open(os.path.join(ROOT, name), encoding="utf-8") as f:
        return list(csv.DictReader(f))


test_rows = read_csv("test_metrics.csv")
cv_rows = read_csv("cv_metrics.csv")

LABEL = {
    "LogisticRegression": "逻辑回归",
    "DecisionTree": "决策树",
    "RandomForest": "随机森林",
    "GradientBoosting": "梯度提升树",
}


def fmt(v):
    return f"{float(v):.4f}"


test_head = "".join(
    "<tr><th>模型</th><th>AUC</th><th>准确率</th><th>精确率</th><th>召回率</th><th>F1</th></tr>"
)
test_body = []
for r in test_rows:
    key = r[""]
    best = key == "GradientBoosting"
    row = f"<tr{' class=best>' if best else '>'}"
    row += f"<td>{LABEL[key]}</td><td>{fmt(r['auc'])}</td><td>{fmt(r['accuracy'])}</td>"
    row += f"<td>{fmt(r['precision'])}</td><td>{fmt(r['recall'])}</td><td>{fmt(r['f1'])}</td></tr>"
    test_body.append(row)
test_table = f"<table>{test_head}{''.join(test_body)}</table>"

cv_head = "<tr><th>模型</th><th>AUC</th><th>F1</th><th>召回率</th><th>精确率</th></tr>"
cv_body = []
for r in cv_rows:
    key = r["model"]
    cv_body.append(
        f"<tr><td>{LABEL[key]}</td><td>{fmt(r['cv_auc_mean'])}</td><td>{fmt(r['cv_f1_mean'])}</td>"
        f"<td>{fmt(r['cv_recall_mean'])}</td><td>{fmt(r['cv_precision_mean'])}</td></tr>"
    )
cv_table = f"<table>{cv_head}{''.join(cv_body)}</table>"

FIELDS = [
    {"key": "gender", "kind": "select", "label": "性别"},
    {"key": "SeniorCitizen", "kind": "select", "label": "是否老年客户"},
    {"key": "Partner", "kind": "select", "label": "是否有伴侣"},
    {"key": "Dependents", "kind": "select", "label": "是否有家属"},
    {"key": "PhoneService", "kind": "select", "label": "是否开通电话服务"},
    {"key": "MultipleLines", "kind": "select", "label": "多线路服务"},
    {"key": "InternetService", "kind": "select", "label": "互联网服务"},
    {"key": "OnlineSecurity", "kind": "select", "label": "在线安全服务"},
    {"key": "OnlineBackup", "kind": "select", "label": "在线备份服务"},
    {"key": "DeviceProtection", "kind": "select", "label": "设备保护服务"},
    {"key": "TechSupport", "kind": "select", "label": "技术支持服务"},
    {"key": "StreamingTV", "kind": "select", "label": "电视流媒体"},
    {"key": "StreamingMovies", "kind": "select", "label": "电影流媒体"},
    {"key": "Contract", "kind": "select", "label": "合同类型"},
    {"key": "PaperlessBilling", "kind": "select", "label": "是否电子账单"},
    {"key": "PaymentMethod", "kind": "select", "label": "支付方式"},
    {"key": "tenure", "kind": "number", "label": "在网时长（月）", "min": 0, "max": 72, "step": 1, "default": 12},
    {"key": "MonthlyCharges", "kind": "number", "label": "月费用（美元）", "min": 0, "max": 150, "step": 5, "default": 70},
    {"key": "TotalCharges", "kind": "number", "label": "累计费用（美元）", "min": 0, "max": 9000, "step": 20, "default": 840},
]

CORE_OPTIONS = {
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
    "PaymentMethod": ["Electronic check", "Mailed check",
                      "Bank transfer (automatic)", "Credit card (automatic)"],
}
OPTIONS = {k: [str(x) for x in v] for k, v in CORE_OPTIONS.items()}

HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>电信客户流失预测 · 交互演示</title>
<style>
:root{--bg:#0F131A;--panel:#161A23;--panel2:#1C2230;--line:#2A3140;--txt:#E6EAF0;--sub:#9AA4B2;--hi:#D9534F;--mid:#E8A13A;--lo:#4C9F70;--accent:#5B8DEF;}
*{box-sizing:border-box;margin:0;padding:0;}
body{background:var(--bg);color:var(--txt);font-family:-apple-system,"Segoe UI","Microsoft YaHei",sans-serif;line-height:1.6;}
.wrap{max-width:1080px;margin:0 auto;padding:24px 20px 64px;}
header h1{font-size:1.7rem;letter-spacing:.5px;}
header .sub{color:var(--sub);margin-top:6px;font-size:.95rem;}
nav{display:flex;flex-wrap:wrap;gap:8px;margin:18px 0;}
nav a{color:var(--sub);text-decoration:none;font-size:.88rem;border:1px solid var(--line);border-radius:20px;padding:5px 13px;}
nav a:hover{color:var(--txt);border-color:var(--accent);}
section{margin-top:34px;}
h2{font-size:1.25rem;margin-bottom:14px;border-left:3px solid var(--accent);padding-left:10px;}
.note{background:var(--panel2);border:1px solid var(--line);border-radius:10px;padding:12px 14px;color:var(--sub);font-size:.88rem;margin-bottom:16px;}
.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px;text-align:center;}
.card .v{font-size:1.7rem;font-weight:700;}
.card .k{color:var(--sub);font-size:.82rem;margin-top:4px;}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:18px;}
figure{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:14px;}
figure img{width:100%;height:auto;border-radius:6px;}
figcaption{color:var(--sub);font-size:.84rem;margin-top:8px;}
table{width:100%;border-collapse:collapse;font-size:.88rem;background:var(--panel);border-radius:12px;overflow:hidden;}
th,td{padding:9px 12px;border-bottom:1px solid var(--line);text-align:left;}
th{color:var(--sub);font-weight:600;}
tr.best td{color:var(--accent);font-weight:600;}
.form-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;}
.field{display:flex;flex-direction:column;gap:5px;}
.field label{color:var(--sub);font-size:.82rem;}
select,input[type=number]{background:var(--panel2);border:1px solid var(--line);border-radius:8px;color:var(--txt);padding:8px 10px;font-size:.9rem;}
input[type=range]{accent-color:var(--accent);}
button{background:var(--accent);color:#fff;border:0;border-radius:10px;padding:11px 22px;font-size:.95rem;cursor:pointer;margin-top:16px;}
button:hover{filter:brightness(1.1);}
button:disabled{opacity:.5;cursor:not-allowed;}
.btn-ghost{background:var(--panel2);color:var(--sub);border:1px solid var(--line);margin-left:10px;}
.btn-ghost:hover{color:var(--txt);border-color:var(--accent);filter:none;}
select:disabled{opacity:.45;cursor:not-allowed;}
.results{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin-top:18px;}
.card .bar{height:8px;background:var(--panel2);border-radius:6px;margin-top:10px;overflow:hidden;}
.card .bar>i{display:block;height:100%;border-radius:6px;transition:width .3s ease;}
.risk-high{color:var(--hi);}.risk-mid{color:var(--mid);}.risk-low{color:var(--lo);}
.factors{margin-top:14px;}
.factors h3{font-size:.92rem;color:var(--sub);margin-bottom:8px;font-weight:600;}
.factors ul{margin:0;padding-left:18px;}
.factors li{font-size:.88rem;color:var(--txt);margin:5px 0;}
.factors li.keep{color:var(--lo);}
.foot{margin-top:40px;padding-top:18px;border-top:1px solid var(--line);color:var(--sub);font-size:.82rem;}
.foot a{color:var(--accent);}
@media(max-width:820px){.cards,.grid2,.form-grid,.results{grid-template-columns:1fr 1fr;}}
@media(max-width:560px){.cards,.grid2,.form-grid,.results{grid-template-columns:1fr;}}
</style>
</head>
<body>
<div class="wrap">
<header>
  <h1>电信客户流失预测 · 交互演示</h1>
  <div class="sub">IBM Telco Customer Churn 数据集 · 传统机器学习四模型对比 · 浏览器端推理</div>
</header>
<nav>
  <a href="#overview">概览</a><a href="#eda">数据探查</a><a href="#compare">模型对比</a>
  <a href="#importance">特征归因</a><a href="#predict">在线预测</a>
</nav>

<section id="overview">
  <h2>概览</h2>
  <div class="note">填写客户信息后，页面在浏览器本地调用已训练的梯度提升树（GBDT）模型估计流失概率。预测结果为模型估计，不代表客户一定会流失。</div>
  <div class="cards">
    <div class="card"><div class="v">7043</div><div class="k">客户样本数</div></div>
    <div class="card"><div class="v">19</div><div class="k">输入特征数</div></div>
    <div class="card"><div class="v">1869</div><div class="k">流失客户数</div></div>
    <div class="card"><div class="v">26.5%</div><div class="k">流失占比</div></div>
  </div>
</section>

<section id="eda">
  <h2>数据探查（EDA）</h2>
  <div class="grid2">
    <figure><img src="__CDN__/fig1_churn_distribution.png" alt="标签分布"><figcaption>标签分布：留存 5174（73.5%）/ 流失 1869（26.5%）</figcaption></figure>
    <figure><img src="__CDN__/fig2_categorical_churn.png" alt="类别维度流失率"><figcaption>关键类别维度的流失率对比</figcaption></figure>
  </div>
  <figure style="margin-top:18px;"><img src="__CDN__/fig3_numeric_distribution.png" alt="数值特征分布"><figcaption>数值特征在留存 / 流失两组间的分布差异</figcaption></figure>
</section>

<section id="compare">
  <h2>模型对比</h2>
  <p style="color:var(--sub);font-size:.88rem;margin-bottom:12px;">训练集做分层 5 折交叉验证，留出测试集做最终评估。</p>
  <div class="grid2">
    <div>
      <h3 style="font-size:.95rem;margin-bottom:8px;color:var(--sub);">交叉验证（训练集，均值）</h3>
      __CV_TABLE__
    </div>
    <div>
      <h3 style="font-size:.95rem;margin-bottom:8px;color:var(--sub);">测试集指标</h3>
      __TEST_TABLE__
    </div>
  </div>
  <div class="grid2" style="margin-top:18px;">
    <figure><img src="__CDN__/fig4_roc_compare.png" alt="ROC 对比"><figcaption>四模型 ROC 曲线对比</figcaption></figure>
    <figure><img src="__CDN__/fig5_confusion_matrix_best.png" alt="最优模型混淆矩阵"><figcaption>最优模型（GBDT）混淆矩阵</figcaption></figure>
  </div>
  <div class="note" style="margin-top:14px;">按测试集 ROC-AUC，<b>梯度提升树（GBDT）</b>表现最优（AUC 0.8434）。逻辑回归与决策树召回率更高，更偏向“不漏掉高风险客户”；GBDT 精确率更高，更偏向“少打扰留存客户”。</div>
</section>

<section id="importance">
  <h2>特征归因</h2>
  <div class="grid2">
    <figure><img src="__CDN__/fig6_feature_importance_best.png" alt="特征重要性"><figcaption>基于最优 GBDT 模型的特征重要性排序</figcaption></figure>
    <div id="impTable"><div class="note">特征重要性加载中…</div></div>
  </div>
</section>

<section id="predict">
  <h2>在线预测</h2>
  <div class="note">填写客户基本属性、订购服务与付费信息，点击“运行模型预测”。分类阈值可在 0.1–0.9 之间调整：调低更敏感、调高更保守。</div>
  <div class="form-grid" id="form"></div>
  <div class="field" style="margin-top:14px;max-width:320px;">
    <label>分类阈值：<span id="thrVal">0.50</span></label>
    <input type="range" id="threshold" min="0.1" max="0.9" step="0.05" value="0.5">
  </div>
  <div>
    <button id="runBtn" disabled>运行模型预测</button>
    <button id="demoHigh" class="btn-ghost" type="button">填入高风险样例</button>
    <button id="demoLow" class="btn-ghost" type="button">填入低风险样例</button>
  </div>
  <div class="results">
    <div class="card"><div class="v" id="prob">—</div><div class="k">模型估计流失概率</div><div class="bar"><i id="probBar"></i></div></div>
    <div class="card"><div class="v" id="label">—</div><div class="k">模型分类结果</div></div>
    <div class="card"><div class="v" id="risk">—</div><div class="k">风险等级</div></div>
  </div>
  <div class="factors" id="factors" style="display:none;"></div>
  <div class="note" id="advice" style="margin-top:14px;"></div>
</section>

<div class="foot">
  <p><b>数据来源：</b>IBM Telco Customer Churn，来自 IBM 公开示例项目仓库
  <a href="https://github.com/IBM/telco-customer-churn-on-icp4d">IBM/telco-customer-churn-on-icp4d</a>，
  共 7043 条虚构电信客户的匿名样本，仅用于教学与非商业研究演示。</p>
  <p style="margin-top:6px;"><b>许可：</b>数据集遵循 Apache License 2.0，Copyright © IBM；本仓库源代码采用 MIT License，Copyright © 2026 zhixv003。</p>
  <p style="margin-top:6px;"><b>模型口径：</b>数值特征中位数填充 + 标准化；类别特征众数填充 + 独热编码；分层 80/20 划分，随机种子 42；在线预测由浏览器端 GBDT 完成，与仓库训练模型一致。</p>
</div>
</div>

<script>
const ASSETS = "__ASSET_CDN__";
const OPTIONS = __OPTIONS_JSON__;
const FIELDS = __FIELDS_JSON__;
let MODEL = null;

const LABELS = {
  Female:"女", Male:"男", 0:"否", 1:"是", Yes:"是", No:"否",
  "No phone service":"无电话服务", "No internet service":"无互联网服务",
  DSL:"DSL", "Fiber optic":"光纤", "No":"无",
  "Month-to-month":"按月签约", "One year":"一年合约", "Two year":"两年合约",
  "Electronic check":"电子支票", "Mailed check":"邮寄支票",
  "Bank transfer (automatic)":"银行自动转账", "Credit card (automatic)":"信用卡自动扣款"
};

function el(key){return document.getElementById(key);}
function val(key){const e=el(key);return e?e.value:"";}

const NET_SERVICES=["OnlineSecurity","OnlineBackup","DeviceProtection","TechSupport","StreamingTV","StreamingMovies"];

function buildForm(){
  const form = document.getElementById("form");
  FIELDS.forEach(f=>{
    const wrap = document.createElement("div"); wrap.className="field";
    const lab = document.createElement("label"); lab.textContent = f.label;
    const e = document.createElement(f.kind==="number"?"input":"select");
    e.id = f.key;
    if(f.kind==="number"){
      e.type="number"; e.min=f.min; e.max=f.max; e.step=f.step; e.value=f.default;
    }else{
      OPTIONS[f.key].forEach(v=>{
        const o=document.createElement("option"); o.value=String(v);
        o.textContent = LABELS[v]!==undefined?LABELS[v]:String(v); e.appendChild(o);
      });
    }
    wrap.appendChild(lab); wrap.appendChild(e); form.appendChild(wrap);
  });
  el("PhoneService").addEventListener("change",applyLinkage);
  el("InternetService").addEventListener("change",applyLinkage);
  el("demoHigh").addEventListener("click",()=>fillDemo(DEMO_HIGH));
  el("demoLow").addEventListener("click",()=>fillDemo(DEMO_LOW));
  applyLinkage();
}

function applyLinkage(){
  const ml=el("MultipleLines");
  if(ml){ if(val("PhoneService")==="No"){ml.value="No phone service";ml.disabled=true;}else{ml.disabled=false;} }
  const netNo=val("InternetService")==="No";
  NET_SERVICES.forEach(k=>{
    const e=el(k); if(!e) return;
    if(netNo){e.value="No internet service";e.disabled=true;}else{e.disabled=false;}
  });
}

const DEMO_HIGH={
  gender:"Female",SeniorCitizen:"1",Partner:"No",Dependents:"No",
  PhoneService:"Yes",MultipleLines:"Yes",InternetService:"Fiber optic",
  OnlineSecurity:"No",OnlineBackup:"No",DeviceProtection:"No",TechSupport:"No",
  StreamingTV:"Yes",StreamingMovies:"Yes",Contract:"Month-to-month",
  PaperlessBilling:"Yes",PaymentMethod:"Electronic check",
  tenure:"6",MonthlyCharges:"95",TotalCharges:"540"
};
const DEMO_LOW={
  gender:"Male",SeniorCitizen:"0",Partner:"Yes",Dependents:"Yes",
  PhoneService:"Yes",MultipleLines:"No",InternetService:"DSL",
  OnlineSecurity:"Yes",OnlineBackup:"Yes",DeviceProtection:"Yes",TechSupport:"Yes",
  StreamingTV:"No",StreamingMovies:"No",Contract:"Two year",
  PaperlessBilling:"No",PaymentMethod:"Bank transfer (automatic)",
  tenure:"60",MonthlyCharges:"65",TotalCharges:"3800"
};
function fillDemo(d){
  FIELDS.forEach(f=>{ const e=el(f.key); if(e&&d[f.key]!==undefined){ e.value=d[f.key]; }});
  applyLinkage();
}

function riskFactors(row){
  const f=[];
  if(row.Contract==="Month-to-month") f.push("按月签约，合同自由度高，是最强的流失信号");
  const t=Number(row.tenure); if(t<=12) f.push("在网仅 "+t+" 个月，客户关系尚不稳定");
  if(row.InternetService==="Fiber optic") f.push("使用光纤宽带，月费偏高、对价格较敏感");
  if(row.OnlineSecurity==="No") f.push("未订购在线安全服务");
  if(row.TechSupport==="No") f.push("未订购技术支持服务");
  if(row.PaymentMethod==="Electronic check") f.push("采用电子支票支付，续费便利性偏弱");
  const mc=Number(row.MonthlyCharges); if(mc>=85) f.push("月费用 "+mc+" 美元，处于较高区间");
  if(row.Partner==="No") f.push("无伴侣，家庭与账户绑定较弱");
  return f;
}
function keepFactors(row){
  const f=[];
  if(row.Contract==="Two year") f.push("签订两年合约，账户绑定较强");
  else if(row.Contract==="One year") f.push("签订一年合约，有一定绑定");
  if(Number(row.tenure)>36) f.push("在网 "+row.tenure+" 个月，使用习惯已形成");
  if(row.OnlineSecurity==="Yes") f.push("已订购在线安全服务");
  if(row.TechSupport==="Yes") f.push("已订购技术支持服务");
  if(["Bank transfer (automatic)","Credit card (automatic)"].includes(row.PaymentMethod)) f.push("自动扣款，续费摩擦小");
  return f;
}
function renderFactors(row,label){
  const box=el("factors");
  const items=label?riskFactors(row):keepFactors(row);
  if(!items.length){box.style.display="none";return;}
  box.style.display="block";
  const title=label?"主要推高流失的因素":"支撑留存的因素";
  const cls=label?"":"keep";
  let html="<h3>"+title+"</h3><ul>";
  items.forEach(x=>{html+='<li class="'+cls+'">'+x+"</li>";});
  html+="</ul>";
  box.innerHTML=html;
}

function renderImportance(imp){
  const box=document.getElementById("impTable");
  let rows='<table><tr><th>#</th><th>特征</th><th>重要性</th></tr>';
  imp.forEach((r,i)=>{
    rows+='<tr><td>'+(i+1)+'</td><td>'+r.feature+'</td><td>'+Number(r.importance).toFixed(5)+'</td></tr>';
  });
  rows+='</table>';
  box.innerHTML=rows;
}

function sigmoid(x){return 1/(1+Math.exp(-x));}

function treePredict(tree,x){
  let node=0;
  while(tree.children_left[node]!==-1){
    const f=tree.feature[node];
    node = x[f]<=tree.threshold[node]?tree.children_left[node]:tree.children_right[node];
  }
  return tree.value[node];
}

function predict(row){
  const vec=[];
  MODEL.numeric_cols.forEach(col=>{
    const m=MODEL.num_meta[col];
    let v=Number(row[col]); if(isNaN(v)) v=m.median;
    vec.push((v-m.mean)/m.scale);
  });
  MODEL.categorical_cols.forEach(col=>{
    const cats=MODEL.cat_meta[col]; const v=String(row[col]);
    const oh=cats.map(c=>c===v?1:0);
    if(!cats.includes(v)){oh.fill(0);}
    vec.push(...oh);
  });
  const g=MODEL.gbdt; let raw=g.init_logodds;
  g.trees.forEach(t=>{ raw += g.learning_rate*treePredict(t,vec); });
  return sigmoid(raw);
}

el("threshold").addEventListener("input",e=>{
  el("thrVal").textContent=Number(e.target.value).toFixed(2);
});

el("runBtn").addEventListener("click",()=>{
  if(!MODEL){return;}
  const row={};
  FIELDS.forEach(f=>{ row[f.key]=el(f.key).value; });
  const proba=predict(row);
  const thr=Number(el("threshold").value);
  const label=proba>=thr?1:0;
  const risk=proba>=0.6?"高风险":(proba>=0.4?"中风险":"低风险");
  const riskCls=risk==="高风险"?"risk-high":(risk==="中风险"?"risk-mid":"risk-low");
  el("prob").textContent=(proba*100).toFixed(1)+"%";
  el("label").textContent=label?"流失":"留存";
  const riskEl=el("risk"); riskEl.textContent=risk; riskEl.className="v "+riskCls;
  const bar=el("probBar");
  bar.style.width=(proba*100)+"%";
  bar.style.background=riskCls==="risk-high"?"var(--hi)":(riskCls==="risk-mid"?"var(--mid)":"var(--lo)");
  renderFactors(row,label);
  const adv=el("advice");
  if(label){
    adv.className="note risk-high";
    adv.textContent="模型判定该客户存在流失倾向，建议优先纳入挽留名单，结合套餐与服务体验跟进。";
  }else{
    adv.className="note risk-low";
    adv.textContent="模型暂未将该客户判定为流失，仍建议持续关注其使用活跃度与费用变化。";
  }
});

async function boot(){
  try{
    const [m,imp]=await Promise.all([
      fetch(ASSETS+"/model.json").then(r=>{if(!r.ok)throw new Error("model");return r.json();}),
      fetch(ASSETS+"/importance.json").then(r=>{if(!r.ok)throw new Error("imp");return r.json();})
    ]);
    MODEL=m;
    renderImportance(imp);
    buildForm();
    document.getElementById("runBtn").disabled=false;
  }catch(e){
    document.getElementById("impTable").innerHTML='<div class="note">模型数据加载失败，请稍后刷新重试。</div>';
    document.getElementById("advice").className="note";
    document.getElementById("advice").textContent="模型数据未能加载，在线预测暂不可用。";
  }
}
boot();
</script>
</body>
</html>
"""

html = (HTML
        .replace("__CDN__", CDN_FIG)
        .replace("__ASSET_CDN__", ASSET_CDN)
        .replace("__TEST_TABLE__", test_table)
        .replace("__CV_TABLE__", cv_table)
        .replace("__OPTIONS_JSON__", json.dumps(OPTIONS, ensure_ascii=False))
        .replace("__FIELDS_JSON__", json.dumps(FIELDS, ensure_ascii=False)))

out = os.path.join(HERE, "deploy.html")
with open(out, "w", encoding="utf-8") as f:
    f.write(html)
print("written:", out, os.path.getsize(out), "bytes")
