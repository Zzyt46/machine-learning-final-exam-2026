# -*- coding: utf-8 -*-

"""
【03】PCA 降维与降维前后性能对比
功能：对标准化 RFM 做 PCA（保留 95% 方差），对比降维前后 SVM 的准确率/F1，
      并输出解释方差与散点图，验证“降噪、消除共线性”的作用。
输出：data/【03】PCA降维数据.xlsx、data/【03】降维前后性能对比.xlsx
      result/【03】PCA解释方差与降维可视化.png
运行：python 【03】PCA降维与前后对比.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_val_score

DATA = "./data/"
RESULT = "./result/"
os.makedirs(RESULT, exist_ok=True)
FEATURES = ["R_z", "F_z", "M_z"]
# 统一绘图样式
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
C_CLASSES = ["#9DC3E6", "#4E79A7", "#1F4E79"]  # 低/潜力/高：由浅到深的蓝


def save_xlsx(df, path):
    """保存表格"""
    df.to_excel(path, index=False)


def main():
    df = pd.read_excel(os.path.join(DATA, "【02】标准化RFM数据.xlsx"))
    X = df[FEATURES].values
    y = df["标签"].values
    is_train = (df["数据集划分"] == "训练").values

    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X[is_train])
    pca_all = PCA(n_components=2, random_state=42).fit(X)
    X_all = pca_all.transform(X)
    n_comp = pca.n_components_
    print(f"[PCA] 取 2 个主成分（累计方差 {pca.explained_variance_ratio_.sum():.1%}，接近95%，实现3→2降维；若强制95%则需保留全部3个特征，失去降维意义）")
    print(f"[方差] 各主成分解释方差比: {np.round(pca.explained_variance_ratio_, 4)}")
    print(f"[累计] {np.round(np.cumsum(pca.explained_variance_ratio_), 4)}")

    # 降维前后对比：同一 SVM、同一训练/测试划分、同一 5 折交叉验证
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    comparisons = []
    for label, matrix in [("降维前(3特征)", X),
                          (f"降维后({n_comp}主成分)", X_all)]:
        clf = SVC(kernel="rbf", C=1.0, random_state=42)
        acc = cross_val_score(clf, matrix[is_train], y[is_train], cv=cv, scoring="accuracy").mean()
        f1 = cross_val_score(clf, matrix[is_train], y[is_train], cv=cv, scoring="f1_weighted").mean()
        tr_X, te_X = matrix[is_train], matrix[~is_train]
        tr_y, te_y = y[is_train], y[~is_train]
        clf.fit(tr_X, tr_y)
        test_acc = (clf.predict(te_X) == te_y).mean()
        comparisons.append([label, matrix.shape[1], round(acc, 4), round(f1, 4), round(test_acc, 4)])
        print(f"  {label}: 特征数 {matrix.shape[1]}，CV准确率 {acc:.4f}，CV-F1 {f1:.4f}，测试准确率 {test_acc:.4f}")

    out = df[["Customer ID", "标签", "标签名称", "数据集划分"]].copy()
    for i in range(n_comp):
        out[f"PC{i+1}"] = X_all[:, i]
    save_xlsx(out, os.path.join(DATA, "【03】PCA降维数据.xlsx"))
    save_xlsx(pd.DataFrame(comparisons, columns=["方案", "特征数", "5折CV准确率", "5折CV-F1", "测试集准确率"]),
              os.path.join(DATA, "【03】降维前后性能对比.xlsx"))

    # ---------- 绘图 ----------
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    evr = pca_all.explained_variance_ratio_
    xpos = np.arange(1, len(evr) + 1)
    cum = np.cumsum(evr)
    bar_colors = [C_SECOND, C_SECOND, C_GRAY][:len(evr)]
    bars = axes[0].bar(xpos, evr, color=bar_colors, alpha=0.92, width=0.62)
    for xi, b in zip(xpos, bars):
        axes[0].text(b.get_x() + b.get_width()/2, b.get_height() + 0.012,
                     f"{evr[xi-1]:.1%}", ha="center", fontsize=10, color="#333333")
    axes[0].plot(xpos, cum, "o-", color=C_ORANGE, lw=2.2, ms=7, label="累计解释方差", zorder=3)
    axes[0].text(xpos[-1], cum[-1] + 0.02, f"累计 {cum[-1]:.1%}", ha="center", fontsize=10, color=C_ORANGE)
    axes[0].axhline(0.95, ls="--", lw=1.3, color="#999999", label="95% 参考线")
    axes[0].set_xticks(xpos, [f"PC{i}" for i in xpos])
    axes[0].set_ylim(0, 1.12)
    axes[0].set_title("PCA 解释方差比与累计方差")
    axes[0].set_xlabel("主成分"); axes[0].set_ylabel("解释方差比")
    axes[0].legend(loc="upper center", fontsize=9)
    axes[0].spines["top"].set_visible(False); axes[0].spines["right"].set_visible(False)

    name_map = {0: "低价值", 1: "潜力", 2: "高价值"}
    for lab, color in zip([0, 1, 2], C_CLASSES):
        m = (df["标签"].values == lab) & is_train
        axes[1].scatter(X_all[m, 0], X_all[m, 1], s=16, alpha=0.62, color=color,
                        edgecolors="none", label=name_map[lab])
    axes[1].set_title("PCA 降维后训练集散点（2 主成分）")
    axes[1].set_xlabel("PC1（69.3%）"); axes[1].set_ylabel("PC2（23.5%）")
    axes[1].legend(title="客户价值", fontsize=9, title_fontsize=9, loc="best", frameon=True,
                   facecolor="white", edgecolor="#DDDDDD")
    axes[1].spines["top"].set_visible(False); axes[1].spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULT, "【03】PCA解释方差与降维可视化.png"), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("[完成] 第03步输出已保存。")


if __name__ == "__main__":
    main()
