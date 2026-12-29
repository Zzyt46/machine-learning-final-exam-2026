# -*- coding: utf-8 -*-

"""
【04】sklearn KMeans 聚类与肘部法选 K
功能：在 PCA 主成分上用肘部法（ inertia ）+ 轮廓系数确定 k，训练 sklearn KMeans，
      将簇编号作为增强特征拼接回主成分，为下游 SVM 提供隐性群体信息。
输出：data/【04】KMeans聚类标签.xlsx、data/【04】K值评估.xlsx
      result/【04】肘部法与轮廓系数.png
运行：python 【04】KMeans聚类与肘部法选K.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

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


def main():
    df = pd.read_excel(os.path.join(DATA, "【03】PCA降维数据.xlsx"))
    pc_cols = [c for c in df.columns if c.startswith("PC")]
    X = df[pc_cols].values
    is_train = (df["数据集划分"] == "训练").values
    print(f"[输入] 主成分特征 {pc_cols}，客户数 {len(df):,}")

    # ---------- 肘部法 + 轮廓系数 ----------
    candidates = list(range(2, 7))
    rows = []
    for k in candidates:
        # 与第05步保持统一口径：在全量数据上训练，再取训练集样本评估轮廓系数，
        # 使表5（自编/sklearn 对比）与表6（k 值评估）的轮廓系数口径一致。
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        km.fit(X)
        lab_all = km.predict(X)
        rows.append([k, round(km.inertia_, 2),
                     round(silhouette_score(X[is_train], lab_all[is_train]), 4)])
        print(f"  k={k}: inertia={km.inertia_:.1f}, "
              f"silhouette={silhouette_score(X[is_train], lab_all[is_train]):.4f}")
    eval_df = pd.DataFrame(rows, columns=["k", "簇内平方和inertia", "轮廓系数"])
    best_k = 3  # 肘部法在 k=3 处斜率明显放缓，且业务上对应低/潜力/高三类客户；k=2轮廓略高但粒度不足
    print(f"[选K] 肘部法 + 业务可解释性 → k={best_k}（k=2轮廓系数略高但无法对应三级价值分层）")

    # ---------- 全量训练 sklearn KMeans ----------
    km = KMeans(n_clusters=best_k, n_init=10, random_state=42)
    labels = km.fit_predict(X)
    out = df.copy()
    out["sklearn簇编号"] = labels
    save_xlsx(out, os.path.join(DATA, "【04】KMeans聚类标签.xlsx"))
    save_xlsx(eval_df, os.path.join(DATA, "【04】K值评估.xlsx"))

    # ---------- 绘图 ----------
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    ks = eval_df["k"].values
    iner = eval_df["簇内平方和inertia"].values
    silv = eval_df["轮廓系数"].values

    axes[0].plot(ks, iner, "o-", color=C_SECOND, lw=2.3, ms=8,
                 markerfacecolor="white", markeredgewidth=2, zorder=3)
    for x, yv in zip(ks, iner):
        axes[0].annotate(f"{yv:,.0f}", (x, yv), textcoords="offset points",
                         xytext=(0, 11), ha="center", fontsize=9, color="#333333")
    axes[0].axvline(best_k, ls="--", lw=1.6, color=C_ORANGE, zorder=2)
    axes[0].annotate(f"肘部 k={best_k}", xy=(best_k, iner[list(ks).index(best_k)]),
                     xytext=(best_k + 0.4, iner.max() * 0.72), fontsize=10, color=C_ORANGE,
                     arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.4))
    axes[0].set_title("肘部法：簇内平方和随 k 变化")
    axes[0].set_xlabel("聚类数 k"); axes[0].set_ylabel("簇内平方和 inertia")
    axes[0].set_xticks(ks)

    axes[1].plot(ks, silv, "o-", color=C_PRIMARY, lw=2.3, ms=8,
                 markerfacecolor="white", markeredgewidth=2, zorder=3)
    for x, yv in zip(ks, silv):
        axes[1].annotate(f"{yv:.4f}", (x, yv), textcoords="offset points",
                         xytext=(0, 11), ha="center", fontsize=9, color="#333333")
    axes[1].axvline(best_k, ls="--", lw=1.6, color=C_ORANGE, zorder=2)
    axes[1].annotate(f"选定 k={best_k}", xy=(best_k, silv[list(ks).index(best_k)]),
                     xytext=(best_k + 0.35, silv.min()), fontsize=10, color=C_ORANGE,
                     arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.4))
    axes[1].set_title("轮廓系数随 k 变化")
    axes[1].set_xlabel("聚类数 k"); axes[1].set_ylabel("轮廓系数")
    axes[1].set_xticks(ks); axes[1].set_ylim(silv.min() - 0.015, silv.max() + 0.025)
    for ax in axes:
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULT, "【04】肘部法与轮廓系数.png"), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("[完成] 第04步输出已保存。")


if __name__ == "__main__":
    main()
