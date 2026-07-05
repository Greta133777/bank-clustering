import streamlit as st
import pandas as pd
#import numpy as np
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from pathlib import Path
import os
st.set_page_config(page_title="银行股聚类分析", layout="wide")

# 稳定获取项目根目录
CURR_FILE = Path(os.path.abspath(__file__))
PROJECT_ROOT = CURR_FILE.parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "banks_fundamentals.csv"

df = pd.read_csv(DATA_PATH)
df["roe_pct"] = (df["eps"] * df["pb"] / df["price"] * 100).round(2)

X = StandardScaler().fit_transform(df[["pe","pb","roe_pct"]].values)
km = KMeans(n_clusters=4, random_state=42, n_init=10)
df["cluster"] = km.fit_predict(X)
cluster_names = {0: "簇1 · 中等银行", 1: "簇2 · 大盘国有行", 2: "簇3 · 弱势银行", 3: "簇4 · 优质银行"}
df["cluster_label"] = df["cluster"].map(cluster_names)

st.sidebar.title("银行股聚类分析")
st.sidebar.markdown("基于 PE / PB / ROE 的 KMeans 聚类 (K=4)")
st.sidebar.markdown("---")
selected_clusters = st.sidebar.multiselect("选择聚类", options=list(cluster_names.values()), default=list(cluster_names.values()))
selected_categories = st.sidebar.multiselect("按类别筛选", options=df["category"].unique(), default=df["category"].unique())
show_raw = st.sidebar.checkbox("显示原始数据表", value=False)

mask = df["cluster_label"].isin(selected_clusters) & df["category"].isin(selected_categories)
plot_df = df[mask].copy()

st.title("A股银行股基本面聚类分析")
st.markdown(f"数据来源: BaoStock (2026-06-22) | 共 {len(df)} 只银行股")

col1, col2, col3, col4 = st.columns(4)
with col1: st.metric("PE 均值", f"{df['pe'].mean():.2f}")
with col2: st.metric("PB 均值", f"{df['pb'].mean():.2f}")
with col3: st.metric("ROE 均值", f"{df['roe_pct'].mean():.1f}%")
with col4: st.metric("银行数量", f"{len(df)}")
st.markdown("---")

col_left, col_right = st.columns(2)
with col_left:
    fig1 = px.scatter(plot_df, x="pb", y="roe_pct", color="cluster_label",
        color_discrete_map=cluster_names, hover_data={"name":True,"pe":True,"pb":True,"roe_pct":True,"category":True},
        labels={"pb":"PB","roe_pct":"ROE(%)","cluster_label":""}, title="PB vs ROE", height=500)
    fig1.update_traces(marker=dict(size=10, line=dict(width=1, color="white")))
    st.plotly_chart(fig1, use_container_width=True)
with col_right:
    fig2 = px.scatter(plot_df, x="pb", y="pe", color="cluster_label",
        color_discrete_map=cluster_names, hover_data={"name":True,"pe":True,"pb":True,"roe_pct":True,"category":True},
        labels={"pb":"PB","pe":"PE","cluster_label":""}, title="PB vs PE", height=500)
    fig2.update_traces(marker=dict(size=10, line=dict(width=1, color="white")))
    st.plotly_chart(fig2, use_container_width=True)

st.markdown("### 聚类中心对比")
cluster_centers = df.groupby("cluster_label").agg(
    数量=("name","count"),PE=("pe","mean"),PB=("pb","mean"),ROE=("roe_pct","mean"),
    成员=("name", lambda x: ", ".join(x))).round(2).reset_index()
cluster_centers.columns = ["聚类","数量","PE","PB","ROE(%)","成员"]
st.dataframe(cluster_centers, use_container_width=True, hide_index=True)

st.markdown("### 聚类解读")
for v in ["簇1 (中等银行): PE/PB/ROE 均处于行业中等水平，以股份制和城商行为主。",
    "簇2 (大盘国有行): PE较高、PB适中、ROE中等。国有大行估值偏高反映系统重要性溢价。",
    "簇3 (弱势银行): PE、PB低，ROE最低(~7%)。市场对其盈利能力持谨慎态度。",
    "簇4 (优质银行): PB最高、ROE最高(~13%)。以招商银行、宁波银行等为代表。"]:
    st.markdown(v)

if show_raw:
    st.markdown("### 原始数据")
    cols = ["code","name","category","price","pe","pb","roe_pct","eps","cluster","cluster_label"]
    st.dataframe(plot_df[cols].sort_values(["cluster","name"]).drop(columns=["cluster"]),
                 use_container_width=True, hide_index=True)

st.markdown("---")
st.caption("数据: BaoStock | 方法: KMeans (sklearn) | 可视化: Plotly + Streamlit")