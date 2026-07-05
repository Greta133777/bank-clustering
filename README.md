# A股银行股基本面聚类分析

基于 **PE（市盈率）**、**PB（市净率）**、**ROE（净资产收益率）** 三个核心维度，使用 **KMeans 聚类算法** 对 A 股 28 只银行股进行量化分类的数据分析项目。

## 项目结构

```
bank-clustering/
├── data/
│   └── banks_fundamentals.csv   # 28只银行股基本面数据（BaoStock）
├── src/
│   └── analysis.py              # EDA + KMeans 聚类分析脚本
├── dashboard/
│   └── app.py                   # Streamlit 交互式 Dashboard
├── outputs/
│   ├── banks_with_cluster.csv   # 带聚类标签的完整数据
│   ├── 01_distribution.png      # 指标分布直方图
│   ├── 02_correlation.png       # 相关性矩阵
│   ├── 03_scatter_category.png  # 按类别散点图
│   ├── 04_k_silhouette.png      # 轮廓系数法选K
│   └── 05_cluster_result.png    # KMeans聚类结果图
├── project_report.docx          # 项目报告
├── presentation.pptx            # 答辩 PPT
└── README.md                    # 运行说明
└── requirements.txt             # 依赖清单
```

## 数据来源

所有数据来源于 **BaoStock（证券宝）** 免费开源 A 股数据接口。

- 行情数据：2026-06-22 日线行情（peTTM、pbMRQ）
- 财务数据：2025 年报（roeAvg、epsTTM）

### 样本构成（28只银行股）

| 类别 | 数量 | 代表银行 |
|------|------|----------|
| 国有大行 | 6 | 工商银行、建设银行、农业银行、中国银行、交通银行、邮储银行 |
| 股份制 | 8 | 招商银行、兴业银行、浦发银行、民生银行、中信银行、光大银行、平安银行、华夏银行 |
| 城商行 | 9 | 宁波银行、南京银行、北京银行、上海银行、杭州银行、成都银行、江苏银行、长沙银行、贵阳银行 |
| 农商行 | 5 | 常熟银行、渝农商行、沪农商行、无锡银行、苏农银行 |

## 聚类结果（K=4, Silhouette=0.4291）

| 簇 | 数量 | PE | PB | ROE | 代表银行 |
|----|------|----|----|-----|---------|
| 簇1 | 9 | 5.2 | 0.50 | 9.7% | 交通银行、兴业银行、平安银行等 |
| 簇2 | 6 | 7.2 | 0.68 | 9.3% | 工商银行、建设银行、农业银行等 |
| 簇3 | 6 | 4.8 | 0.34 | 7.2% | 浦发银行、民生银行、光大银行等 |
| 簇4 | 7 | 5.9 | 0.79 | 13.3% | 招商银行、宁波银行、杭州银行等 |

## 运行说明

### 环境要求

```
Python 3.13.9
pandas
numpy
scikit-learn
matplotlib
plotly
baostock
streamlit
```

### 运行步骤

```bash
# 1.打开终端，来到bank-clustering目录，例如：cd D:\bank-clustering
# 2. EDA + 聚类分析
python src/analysis.py
# 3. 启动 Dashboard
streamlit run dashboard/app.py
# 浏览器打开 http://localhost:8501
```

## 技术栈

- **数据处理**: Pandas, NumPy
- **数据获取**: BaoStock
- **机器学习**: scikit-learn（KMeans, StandardScaler）
- **可视化**: Matplotlib, Plotly
- **Dashboard**: Streamlit

## 核心结论

1. KMeans 聚类(K=4)能有效区分不同类型银行股，聚类结果业务可解释性强
2. 银行业内部基本面分化严重：优质银行 ROE(13.3%)是弱势银行(7.2%)的 1.85 倍
3. PB 估值分化更显著：优质银行(0.79) vs 弱势银行(0.34)，相差 2.3 倍
4. 传统行业分类与聚类结果不完全一致，跨类别的优质银行群体正在形成
