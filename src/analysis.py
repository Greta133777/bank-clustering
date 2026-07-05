"""银行股基本面聚类分析 - EDA + KMeans"""
import pandas as pd, matplotlib, os, warnings
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
warnings.filterwarnings("ignore")

plt.rcParams["font.family"] = ["Noto Sans SC", "SimHei", "Microsoft YaHei", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

# 直接向上回溯一层，拿到项目根目录
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(ROOT, "data", "banks_fundamentals.csv")
OUT = os.path.join(ROOT, "outputs")
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(DATA_PATH)
print(f"加载 {len(df)} 只银行股")

# 计算修正指标
df["roe_pct"] = (df["eps"] * df["pb"] / df["price"] * 100).round(2)
print(df[["name","pe","pb","roe_pct"]].describe().round(2))

colors_cat = {"国有大行":"#CC5500","股份制":"#2558A0","城商行":"#1E7A4A","农商行":"#9B4DCA"}

# --- 1. 分布图 ---
fig, axes = plt.subplots(1, 3, figsize=(14,4))
for i, (col, label) in enumerate([("pe","市盈率 PE"),("pb","市净率 PB"),("roe_pct","ROE(%)")]):
    for cat in colors_cat:
        sub = df[df["category"]==cat]
        axes[i].hist(sub[col], bins=8, alpha=0.6, label=cat, color=colors_cat[cat])
    axes[i].set_xlabel(label); axes[i].set_ylabel("频数"); axes[i].legend(fontsize=8)
plt.suptitle("银行股基本面指标分布", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "01_distribution.png"), dpi=150)
plt.close()
print("  [1/5] 分布图")

# --- 2. 相关性矩阵 ---
corr = df[["pe","pb","roe_pct"]].corr()
fig, ax = plt.subplots(figsize=(5,4))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(3)); ax.set_yticks(range(3))
ax.set_xticklabels(["PE","PB","ROE"]); ax.set_yticklabels(["PE","PB","ROE"])
for i in range(3):
    for j in range(3):
        v = corr.iloc[i,j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=12,
                fontweight="bold", color="white" if abs(v)>0.5 else "black")
plt.colorbar(im, shrink=0.8)
plt.title("指标相关性", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "02_correlation.png"), dpi=150)
plt.close()
print(f"  [2/5] 相关矩阵 (PE-PB: {corr.loc['pe','pb']:.3f})")

# --- 3. 散点图(按类别) ---
fig, axes = plt.subplots(1, 2, figsize=(14,6))
pairs = [(axes[0],"pb","roe_pct","市净率 PB","ROE(%)"),
         (axes[1],"pb","pe","市净率 PB","市盈率 PE")]
for ax, xc, yc, xl, yl in pairs:
    for cat in colors_cat:
        sub = df[df["category"]==cat]
        ax.scatter(sub[xc], sub[yc], s=80, label=cat, color=colors_cat[cat],
                   edgecolors="white", linewidth=0.5, alpha=0.85)
    for _, r in df.iterrows():
        ax.annotate(r["name"], (r[xc], r[yc]), fontsize=6, alpha=0.7,
                     xytext=(3,3), textcoords="offset points")
    ax.set_xlabel(xl); ax.set_ylabel(yl); ax.legend(fontsize=9)
plt.suptitle("银行股基本面散点图（按类别）", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "03_scatter_category.png"), dpi=150)
plt.close()
print("  [3/5] 散点图")

# --- 4. KMeans (Silhouette) ---
X = StandardScaler().fit_transform(df[["pe","pb","roe_pct"]].values)
K_range = list(range(2, 9))
sil_scores = [silhouette_score(X, KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X)) for k in K_range]
fig, ax = plt.subplots(figsize=(7,4))
ax.plot(K_range, sil_scores, "o-", color="#CC5500", linewidth=2)
ax.axvline(x=4, color="gray", linestyle="--", alpha=0.5)
ax.set_xlabel("K"); ax.set_ylabel("Silhouette Score")
ax.set_title("轮廓系数法选K", fontsize=13, fontweight="bold"); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "04_k_silhouette.png"), dpi=150)
plt.close()
print(f"  [4/5] K选取图 (K=4: {sil_scores[K_range.index(4)]:.4f})")

# --- 5. 最终聚类 K=4 ---
scaler = StandardScaler()
km = KMeans(n_clusters=4, random_state=42, n_init=10)
df["cluster"] = km.fit_predict(scaler.fit_transform(df[["pe","pb","roe_pct"]].values))
centers = scaler.inverse_transform(km.cluster_centers_)
print("\n聚类结果 (K=4):")
for ci in range(4):
    sub = df[df["cluster"]==ci]
    print(f"  簇{ci+1} ({len(sub)}只): PE={centers[ci,0]:.1f} PB={centers[ci,1]:.2f} ROE={centers[ci,2]:.1f}%")
    print(f"      成员: {', '.join(sub['name'].values)}")

# 聚类散点图
cl_colors = ["#CC5500","#2558A0","#1E7A4A","#9B4DCA"]
fig, axes = plt.subplots(1, 2, figsize=(14,6))
for ax, xc, yc, xl, yl in [(axes[0],"pb","roe_pct","市净率 PB","ROE(%)"),
                           (axes[1],"pb","pe","市净率 PB","市盈率 PE")]:
    for ci in range(4):
        sub = df[df["cluster"]==ci]
        ax.scatter(sub[xc], sub[yc], s=100, c=cl_colors[ci], label=f"簇{ci+1}",
                   edgecolors="white", linewidth=0.5, alpha=0.85)
    for _, r in df.iterrows():
        ax.annotate(r["name"], (r[xc], r[yc]), fontsize=6.5, alpha=0.7,
                     xytext=(3,3), textcoords="offset points")
    ax.set_xlabel(xl); ax.set_ylabel(yl); ax.legend(fontsize=10)
plt.suptitle("KMeans 聚类结果 (K=4)", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "05_cluster_result.png"), dpi=150)
plt.close()
print("  [5/5] 聚类结果图")

# 交叉表
ct = pd.crosstab(df["category"], df["cluster"])
print(f"\n类别 vs 聚类交叉表:\n{ct}")
df.to_csv(os.path.join(OUT, "banks_with_cluster.csv"), index=False, encoding="utf-8-sig")
print("\n分析完成!")
