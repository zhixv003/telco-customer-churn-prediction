# 电信客户流失预测 · Telco Customer Churn Prediction

基于 **IBM Telco Customer Churn** 公开数据集的客户流失预测课题：完成数据探查与预处理，对比四种传统机器学习模型（逻辑回归、决策树、随机森林、梯度提升树），通过分层 5 折交叉验证与测试集多指标评估，产出 ROC 曲线、混淆矩阵与特征重要性分析。

> 模型类型：传统（统计）机器学习，scikit-learn 实现；结构化表格小数据，不涉及深度学习 / 神经网络。

## 数据集

- 来源：IBM Telco Customer Churn（7043 条客户记录 × 21 列）
- 标签 `Churn`：留存 5174（73.5%），流失 1869（26.5%）
- 预处理：数值特征中位数填充 + 标准化；类别特征众数填充 + 独热编码；按标签分层划分训练集 80% / 测试集 20%，随机种子 42

## 对比模型

| 模型 | 优点与特点 | 定位 | 短板 / 取舍 |
| --- | --- | --- | --- |
| 逻辑回归 LR | 线性模型，可解释性最强：系数正负直接对应特征推高 / 拉低流失的方向；训练快、稳定 | 基线对照 | 表达不了非线性关系与复杂特征交互 |
| 决策树 DT | 单棵规则树，判定逻辑可翻译成业务 if-else，可读性好 | 直观展示判定依据 | 容易过拟合、方差大，对数据扰动敏感 |
| 随机森林 RF | 多棵树 bagging 投票取平均，降方差、抗过拟合，对量纲和噪声不敏感 | 稳健的集成对照 | 模型体积大、推断偏慢，解释性弱于单树 |
| 梯度提升树 GBDT | 串行逐棵拟合残差，表格数据上精度通常最高，特征利用充分 | 本课题最优模型 | 对超参数更敏感，训练比随机森林慢 |

## 实验结果（测试集，种子 42）

| 模型 | AUC | 准确率 | 精确率 | 召回率 | F1 |
| --- | --- | --- | --- | --- | --- |
| 逻辑回归 | 0.8414 | 0.7374 | 0.5034 | 0.7834 | 0.6130 |
| 决策树 | 0.8323 | 0.7551 | 0.5269 | 0.7594 | 0.6221 |
| 随机森林 | 0.8216 | 0.7686 | 0.5561 | 0.6364 | 0.5935 |
| 梯度提升树 | **0.8434** | **0.8062** | **0.6735** | 0.5241 | 0.5895 |

按测试集 ROC-AUC，**梯度提升树（GBDT）表现最优**。逻辑回归与决策树召回率更高，更偏向"不漏掉高风险客户"；GBDT 精确率更高，更偏向"少打扰留存客户"，可通过调整分类阈值进一步权衡。

## 快速开始

```bash
pip install -r requirements.txt
cd src
python eda.py            # 生成三张 EDA 图到 figures/
python train_compare.py  # 训练、交叉验证、测试集评估并出图，写出指标 CSV
```

### 启动 Streamlit 交互演示

在仓库根目录下执行：

```bash
streamlit run streamlit-app/app.py
```

应用包含五个页面：概览、数据探查、模型对比、特征归因、在线预测；数据复用根目录 `data/`，无需重复下载。在线预测页可在四个模型间切换，对照同一客户在不同模型下的流失概率与风险等级，并展示所选模型的测试集 AUC / F1。

**已部署在线应用（Streamlit Community Cloud，浏览器直接打开）**：https://wje6h6hpj8gvjg4ffsjcdg.streamlit.app/

### 静态成果展示页

`site/index.html` 为单页静态展示（概览指标、EDA 图、四模型对比表与 ROC / 混淆矩阵 / 特征重要性图、模型定位、数据与许可），由 `site/build.py` 依据仓库内指标 CSV 与 `figures/` 图表生成，图片经 jsDelivr CDN 引用。指标或图表更新后，在仓库根目录执行 `python site/build.py` 即可重新生成。

### 浏览器端交互应用

`webapp/index.html` 为单页静态交互应用：填写客户信息后，模型在浏览器端本地推理，直接给出流失概率（带风险着色进度条）、分类结果与风险等级，无需 Python 后端。表单选项按业务规则联动（未开通电话 / 互联网服务时，对应增值服务自动锁定为“无服务”），提供高 / 低风险样例一键填充，并在预测后列出命中的主要流失风险因素或支撑留存的因素。预处理参数与 GBDT 树结构由 `webapp/export_model.py` 从仓库口径训练导出，页面由 `webapp/build.py` 生成；图表经 jsDelivr CDN 引用。重新生成：先 `python webapp/export_model.py`，再 `python webapp/build.py`。

`webapp/deploy.html` 为公开静态托管版本：模型与特征重要性在页面加载时从 jsDelivr CDN 拉取，页面本体更小，由 `webapp/build_deploy.py` 生成。

在线预览（浏览器直接打开，无需登录）：https://mcp.edgeone.site/share/iKwE4qzELX7UYpQ4s2LwW

## 目录结构

```
churn-prediction/
├── data/                  # Telco-Customer-Churn.csv
├── src/
│   ├── config.py          # 路径、随机种子、特征分组、交叉验证折数
│   ├── data_prep.py       # 加载、清洗、编码、标准化、分层划分
│   ├── eda.py             # 数据探查可视化
│   └── train_compare.py   # 四模型训练、交叉验证、评估与出图
├── streamlit-app/          # Streamlit 交互演示
│   ├── app.py            # 主界面与页面路由
│   ├── core.py           # 建模层（数据、四模型、指标、归因）
│   ├── viz.py            # EDA / ROC / 混淆矩阵 / 特征重要性绘图
│   └── requirements.txt   # 应用依赖清单
├── webapp/                 # 浏览器端静态交互应用
│   ├── index.html        # 单页应用（由 build.py 生成，模型内嵌、浏览器端推理）
│   ├── deploy.html       # 公开托管版（由 build_deploy.py 生成，模型走 CDN）
│   ├── build.py          # 内嵌模型静态页生成脚本
│   ├── build_deploy.py  # 外链模型托管页生成脚本
│   ├── export_model.py   # 导出预处理参数与 GBDT 树结构
│   └── assets/           # 模型参数与特征重要性 JSON
├── site/                   # 静态成果展示页
│   ├── index.html        # 单页展示（由 build.py 生成）
│   └── build.py          # 展示页生成脚本
├── figures/                # EDA、ROC、混淆矩阵、特征重要性图
├── cv_metrics.csv          # 5 折交叉验证指标
├── test_metrics.csv        # 测试集指标
├── requirements.txt
└── REPRODUCTION.md         # 环境、复跑步骤与结果解读
```

## 业务观察

高流失倾向客户的典型特征：按月签约、在网时间短、光纤高月费、未购买在线安全 / 技术支持服务、使用电子支票支付（见特征重要性图 `figures/fig6_feature_importance_best.png`）。

## 部署到 Streamlit Cloud

应用已部署到 Streamlit Community Cloud：

- 仓库：`zhixv003/telco-customer-churn-prediction`，分支 `main`
- 主入口：`streamlit-app/app.py`，Python 3.12
- 在线地址：https://wje6h6hpj8gvjg4ffsjcdg.streamlit.app/

重新部署方式：推送 `main` 分支后，Cloud 自动检测新提交并重建；依赖由 `requirements.txt` 自动安装。

## 数据来源

数据集为 **IBM Telco Customer Churn**，来自 IBM 公开示例项目仓库 [`IBM/telco-customer-churn-on-icp4d`](https://github.com/IBM/telco-customer-churn-on-icp4d)，共 7043 条虚构电信客户的匿名样本，用于教学与分析。详细出处与许可见 [`data/SOURCE.md`](data/SOURCE.md)。

## 许可

| 内容 | 许可 | 版权归属 |
| --- | --- | --- |
| 本仓库源代码（`src/`、`streamlit-app/` 等） | MIT License（见根目录 `LICENSE`） | Copyright © 2026 zhixv003 |
| 数据集文件（`data/Telco-Customer-Churn.csv`） | Apache License 2.0 | Copyright © IBM |

本仓库代码采用 MIT 开源；数据集遵循其原始 Apache 2.0 许可，仅用于教学与非商业研究演示，数据集版权归 IBM 所有。
