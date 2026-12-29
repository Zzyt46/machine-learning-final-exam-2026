# -*- coding: utf-8 -*-

"""
【05】自编 KMeans 核心算法（不调用 sklearn.cluster.KMeans）
功能：手写欧式距离、随机初始化质心、样本分配、质心更新、迭代收敛；
      在 PCA 主成分上运行，与 sklearn KMeans 对比轮廓系数/inertia，
      并将自编簇编号作为增强特征送入 SVM，得到自编版融合模型结果。
关键公式：
    距离 d(x, μj) = sqrt( Σ_i (x_i - μ_ji)^2 )
    质心更新 μj = (1/|Cj|) Σ_{x∈Cj} x
    收敛判据 ||μ_new - μ_old|| < tol
输出：data/【05】自编KMeans结果.xlsx、data/【05】自编vs_sklearn对比.xlsx
      result/【05】自编KMeans聚类可视化.png
运行：python 【05】自编KMeans核心算法.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score, accuracy_score, f1_score
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_val_score

DATA = "./data/"
RESULT = "./result/"
os.makedirs(RESULT, exist_ok=True)
#  统一绘图样式
plt.rcParams.update({
    "font.sans-serif": ["SimHei", "Microsoft YaHei"], "axes.unicode_minus": False,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": "#555555", "axes.linewidth": 0.9,
    "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.labelsize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "legend.fontsize": 10, "legend.frameon": False,
    "axes.grid": True, "grid.color": "#E4E9F0", "grid.linestyle": "--", "grid.linewidth": 0.7,
    "figure.dpi": 120,
})
C_PRIMARY, C_SECOND, C_ORANGE, C_GRAY = "#1F4E79", "#4E79A7", "#C55A11", "#8C8C8C"


def save_xlsx(df, path):
    """保存表格"""
    df.to_excel(path, index=False)


class MyKMeans:
    """自编 KMeans：仅实现距离计算与质心迭代核心，不含 k-means++ 与多次重启。"""

    def __init__(self, k=3, max_iter=100, tol=1e-4, seed=42):
        self.k, self.max_iter, self.tol, self.seed = k, max_iter, tol, seed

    @staticmethod
    def euclidean(X, centers):
        # d(x, μ) = sqrt( Σ (x-μ)^2 )，利用广播一次算完所有样本到所有质心的距离
        return np.sqrt(((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2))

    def fit_predict(self, X):
        rng = np.random.default_rng(self.seed)
        idx = rng.choice(len(X), self.k, replace=False)
        centers = X[idx].copy()  # 简单随机初始化（对比 sklearn 的 k-means++）
        self.history_ = []
        for it in range(self.max_iter):
            dist = self.euclidean(X, centers)
            labels = dist.argmin(axis=1)
            new_centers = centers.copy()
            for j in range(self.k):
                pts = X[labels == j]
                if len(pts) > 0:
                    new_centers[j] = pts.mean(axis=0)  # 质心更新
                else:  # 空簇兜底：重新随机放到一个样本上
                    new_centers[j] = X[rng.integers(len(X))]
            shift = np.linalg.norm(new_centers - centers)
            self.history_.append(shift)
            centers = new_centers
            if shift < self.tol:
                print(f"[自编KMeans] 第 {it+1} 轮收敛，质心移动 {shift:.6f}")
                break
        self.centers_ = centers
        self.n_iter_ = it + 1
        self.labels_ = self.euclidean(X, centers).argmin(axis=1)
        self.inertia_ = ((X - centers[self.labels_]) ** 2).sum()
        return self.labels_


def main():
    df = pd.read_excel(os.path.join(DATA, "【04】KMeans聚类标签.xlsx"))
    pc_cols = [c for c in df.columns if c.startswith("PC")]
    X = df[pc_cols].values
    y = df["标签"].values
    is_train = (df["数据集划分"] == "训练").values
    k = int(df["sklearn簇编号"].nunique())

    # ---------- 自编 KMeans ----------
    my = MyKMeans(k=k, seed=7)
    my_labels = my.fit_predict(X)
    df["自编簇编号"] = my_labels
    sil_my = silhouette_score(X[is_train], my_labels[is_train])
    sil_sk = silhouette_score(X[is_train], df.loc[is_train, "sklearn簇编号"].values)
    print(f"[对比] 自编 silhouette={sil_my:.4f} / sklearn={sil_sk:.4f}")
    print(f"[对比] 自编 inertia={my.inertia_:.1f}，迭代 {my.n_iter_} 轮；随机初始化易落入局部最优")

    # ---------- 增强特征 → SVM（验证自编标签的可用性） ----------
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for tag, col in [("sklearn版", "sklearn簇编号"), ("自编版", "自编簇编号")]:
        feat = np.column_stack([X, pd.get_dummies(df[col], prefix="cluster").values.astype(float)])
        cv_f1 = cross_val_score(SVC(kernel="rbf", random_state=42), feat[is_train], y[is_train],
                                cv=cv, scoring="f1_weighted").mean()
        clf = SVC(kernel="rbf", random_state=42).fit(feat[is_train], y[is_train])
        pred = clf.predict(feat[~is_train])
        print(f"[{tag}融合] CV-F1={cv_f1:.4f}, 测试F1={f1_score(y[~is_train], pred, average='weighted'):.4f}, "
              f"测试准确率={accuracy_score(y[~is_train], pred):.4f}")

    # sklearn 在同口径（全量数据）上的 inertia，便于与自编版直接对比
    from sklearn.cluster import KMeans as SkKMeans
    sk_model = SkKMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    sk_inertia = sk_model.inertia_

    save_xlsx(df[["Customer ID"] + pc_cols + ["标签", "标签名称", "数据集划分", "sklearn簇编号", "自编簇编号"]],
              os.path.join(DATA, "【05】自编KMeans结果.xlsx"))
    save_xlsx(pd.DataFrame([
        ["自编KMeans", "随机初始化", sil_my, my.inertia_, my.n_iter_],
        ["sklearn KMeans", "k-means++ + 多次重启", sil_sk, sk_inertia, "-"],
    ], columns=["算法", "初始化方式", "轮廓系数", "inertia", "迭代轮数"]),
        os.path.join(DATA, "【05】自编vs_sklearn对比.xlsx"))
    print(f"[对比] inertia 同口径：自编={my.inertia_:.2f} / sklearn={sk_inertia:.2f}")

    # ---------- 多随机种子稳健性检验：验证“结果一致”是数据特性的真实体现 ----------
    robust_rows = []
    for seed in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]:
        lab = MyKMeans(k=k, seed=seed).fit_predict(X)
        robust_rows.append([seed, round(silhouette_score(X[is_train], lab[is_train]), 4)])
    robust_df = pd.DataFrame(robust_rows, columns=["随机种子", "轮廓系数"])
    save_xlsx(robust_df, os.path.join(DATA, "【05】多种子稳健性检验.xlsx"))
    print(f"[稳健性] 10 个随机种子轮廓系数范围 "
          f"{robust_df['轮廓系数'].min():.4f}~{robust_df['轮廓系数'].max():.4f}，"
          f"标准差 {robust_df['轮廓系数'].std():.6f}")

    # ---------- 绘图：两种划分结果并排（离散色 + 质心标注） ----------
    from matplotlib.colors import ListedColormap, BoundaryNorm
    cmap = ListedColormap(["#9DC3E6", "#4E79A7", "#1F4E79"])
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    for ax, col, title, centers in zip(
            axes, ["sklearn簇编号", "自编簇编号"],
            ["sklearn KMeans（k-means++）", "自编 KMeans（简单随机初始化）"],
            [None, my.centers_]):
        sc = ax.scatter(X[:, 0], X[:, 1], c=df[col], cmap=cmap, norm=norm,
                        s=16, alpha=0.75, edgecolors="none", zorder=2)
        if centers is not None:
            ax.scatter(centers[:, 0], centers[:, 1], marker="X", s=170,
                       c="#C55A11", edgecolors="white", linewidths=1.2,
                       label="自编质心", zorder=4)
            ax.legend(loc="upper left", fontsize=9)
        cb = fig.colorbar(sc, ax=ax, ticks=[0, 1, 2], fraction=0.046, pad=0.03)
        cb.ax.set_yticklabels(["簇 0", "簇 1", "簇 2"])
        cb.set_label("聚类簇编号")
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.suptitle("KMeans 聚类结果对比（PCA 主成分空间，k=3）", fontsize=15, fontweight="bold", y=1.0)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULT, "【05】自编KMeans聚类可视化.png"), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("[完成] 第05步输出已保存。")


if __name__ == "__main__":
    main()
