# -*- coding: utf-8 -*-

"""
【07】消融实验、参数敏感性与新客户预测演示
功能：
  1) 消融：去掉 KMeans 增强特征（PCA+SVM） vs 融合（PCA+KMeans+SVM），量化簇特征贡献；
  2) 参数敏感性：k=2/3/4/5 与 SVM 线性核/rbf核对下游 F1 的影响；
  3) 偏差-方差讨论所需数据：训练集与CV集表现对比；
  4) 模拟新客户 RFM 输入 → 输出客户价值等级，完成预测闭环。
输出：data/【07】消融实验.xlsx、data/【07】参数敏感性.xlsx、data/【07】新客户预测示例.xlsx
      result/【07】消融与参数敏感性.png
运行：python 【07】消融实验与参数敏感性.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.cluster import KMeans
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, accuracy_score, f1_score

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
LABEL_NAME = {0: "低价值客户", 1: "潜力客户", 2: "高价值客户"}


def save_xlsx(df, path):
    """保存表格"""
    df.to_excel(path, index=False)


def main():
    df = pd.read_excel(os.path.join(DATA, "【05】自编KMeans结果.xlsx"))
    pc_cols = [c for c in df.columns if c.startswith("PC")]
    P = df[pc_cols].values
    y = df["标签"].values
    is_train = (df["数据集划分"] == "训练").values
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    def eval_model(X, mask=is_train):
        m = SVC(kernel="rbf", C=1.0, random_state=42)
        cvf = cross_val_score(m, X[mask], y[mask], cv=cv, scoring="f1_weighted").mean()
        cva = cross_val_score(m, X[mask], y[mask], cv=cv, scoring="accuracy").mean()
        m.fit(X[mask], y[mask])
        te = ~mask
        pred = m.predict(X[te])
        return cva, cvf, accuracy_score(y[te], pred), f1_score(y[te], pred, average="weighted")

    # ---------- 1. 消融实验 ----------
    X_plain = P
    X_fusion = np.column_stack([P, pd.get_dummies(df["sklearn簇编号"], prefix="c").values.astype(float)])
    X_self = np.column_stack([P, pd.get_dummies(df["自编簇编号"], prefix="c").values.astype(float)])
    ablation = []
    for name, X in [("消融组：PCA+SVM(无簇特征)", X_plain),
                    ("完整组：PCA+sklearnKMeans+SVM", X_fusion),
                    ("完整组：PCA+自编KMeans+SVM", X_self)]:
        a, f, ta, tf = eval_model(X)
        ablation.append([name, round(a, 4), round(f, 4), round(ta, 4), round(tf, 4)])
        print(f"[消融] {name}: CV-F1={f:.4f}, 测试F1={tf:.4f}")
    save_xlsx(pd.DataFrame(ablation, columns=["方案", "CV准确率", "CV-F1", "测试准确率", "测试F1"]),
              os.path.join(DATA, "【07】消融实验.xlsx"))

    # ---------- 2. 参数敏感性：k 与核函数 ----------
    sens = []
    for k in [2, 3, 4, 5]:
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        lab = km.fit_predict(P)
        sil = silhouette_score(P[is_train], lab[is_train])
        Xk = np.column_stack([P, pd.get_dummies(lab, prefix="c").values.astype(float)])
        for kernel in ["linear", "rbf"]:
            m = SVC(kernel=kernel, C=1.0, random_state=42)
            f = cross_val_score(m, Xk[is_train], y[is_train], cv=cv, scoring="f1_weighted").mean()
            m.fit(Xk[is_train], y[is_train])
            tf = f1_score(y[~is_train], m.predict(Xk[~is_train]), average="weighted")
            sens.append([k, kernel, round(sil, 4), round(f, 4), round(tf, 4)])
            print(f"[参数] k={k}, kernel={kernel}: 轮廓{sil:.4f}, CV-F1={f:.4f}, 测试F1={tf:.4f}")
    save_xlsx(pd.DataFrame(sens, columns=["k", "核函数", "轮廓系数", "CV-F1", "测试F1"]),
              os.path.join(DATA, "【07】参数敏感性.xlsx"))

    # ---------- 3. 偏差-方差：过拟合观察 ----------
    m = SVC(kernel="rbf", C=1.0, random_state=42).fit(X_fusion[is_train], y[is_train])
    train_f1 = f1_score(y[is_train], m.predict(X_fusion[is_train]), average="weighted")
    cv_f1 = cross_val_score(SVC(kernel="rbf", random_state=42), X_fusion[is_train], y[is_train],
                            cv=cv, scoring="f1_weighted").mean()
    print(f"[偏差方差] 训练集F1={train_f1:.4f}, CV-F1={cv_f1:.4f}（差距 {train_f1-cv_f1:.4f}）")
    save_xlsx(pd.DataFrame([["融合模型", round(train_f1, 4), round(cv_f1, 4), round(train_f1-cv_f1, 4)]],
                           columns=["模型", "训练集F1", "交叉验证F1", "差距"]),
              os.path.join(DATA, "【07】偏差方差分析.xlsx"))

    # ---------- 4. 新客户预测演示（完整流水线） ----------
    clean = pd.read_excel(os.path.join(DATA, "【02】标准化RFM数据.xlsx"))
    scaler = StandardScaler().fit(clean[["R", "F", "M"]])
    pca = PCA(n_components=2, random_state=42).fit(scaler.transform(clean[["R", "F", "M"]]))
    km = KMeans(n_clusters=int(df["sklearn簇编号"].nunique()), n_init=10, random_state=42).fit(pca.transform(scaler.transform(clean[["R", "F", "M"]])))
    # 用全部已标定数据训练最终 SVM
    final = SVC(kernel="rbf", C=1.0, random_state=42).fit(X_fusion, y)

    samples = pd.DataFrame({
        "R": [10, 90, 300, 45, 180],
        "F": [30, 8, 2, 15, 4],
        "M": [8000, 1200, 120, 3500, 600],
    }, index=["新客户A", "新客户B", "新客户C", "新客户D", "新客户E"])
    Z = scaler.transform(samples[["R", "F", "M"]])
    PC = pca.transform(Z)
    train_dummy = pd.get_dummies(df["sklearn簇编号"], prefix="c")
    CL = pd.get_dummies(km.predict(PC), prefix="c").reindex(
        columns=train_dummy.columns, fill_value=0).values.astype(float)
    X_new = np.column_stack([PC, CL])
    assert X_new.shape[1] == X_fusion.shape[1], f"特征维度不一致 {X_new.shape} vs {X_fusion.shape}"
    pred = final.predict(X_new)
    samples["预测等级"] = [LABEL_NAME[i] for i in pred]
    save_xlsx(samples, os.path.join(DATA, "【07】新客户预测示例.xlsx"))
    print("\n[新客户预测]\n", samples)

    # ---------- 绘图 ----------
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    nm = ["无簇特征", "sklearn融合", "自编融合"]
    f1vals = [a[4] for a in ablation]
    bars = axes[0].bar(range(len(nm)), f1vals,
                       color=[C_GRAY, C_PRIMARY, C_SECOND], width=0.55,
                       edgecolor="white", linewidth=0.6, zorder=3)
    for b, v in zip(bars, f1vals):
        axes[0].text(b.get_x() + b.get_width()/2, b.get_height() + 0.0015,
                     f"{v:.4f}", ha="center", fontsize=10, fontweight="bold", color="#333333")
    axes[0].annotate("", xy=(1, f1vals[1]), xytext=(0, f1vals[0]),
                     arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.8))
    axes[0].text(0.5, (f1vals[0] + f1vals[1])/2 + 0.002, f"+{f1vals[1]-f1vals[0]:.4f}",
                 ha="center", fontsize=10, color=C_ORANGE, fontweight="bold")
    axes[0].set_xticks(range(len(nm)), nm, fontsize=10)
    axes[0].set_title("消融实验：聚类特征的贡献（测试集 F1）")
    axes[0].set_ylabel("加权 F1")
    axes[0].set_ylim(min(f1vals) - 0.02, max(f1vals) + 0.014)

    sens_df = pd.DataFrame(sens, columns=["k", "核函数", "轮廓系数", "CV-F1", "测试F1"])
    for kernel, color in [("linear", C_SECOND), ("rbf", C_ORANGE)]:
        sub = sens_df[sens_df["核函数"] == kernel]
        axes[1].plot(sub["k"], sub["CV-F1"], "o-", color=color, lw=2.3, ms=8,
                     markerfacecolor="white", markeredgewidth=2, label=f"{kernel} 核 CV-F1", zorder=3)
        for x, yv in zip(sub["k"], sub["CV-F1"]):
            axes[1].annotate(f"{yv:.4f}", (x, yv), textcoords="offset points",
                             xytext=(0, 10), ha="center", fontsize=8.5, color="#444444")
    axes[1].axvline(3, ls="--", lw=1.4, color="#AAAAAA")
    axes[1].set_title("k 值与核函数敏感性（5 折 CV-F1）")
    axes[1].set_xlabel("聚类数 k"); axes[1].set_ylabel("CV-F1")
    axes[1].set_xticks([2, 3, 4, 5])
    axes[1].legend(fontsize=10, loc="best")
    for ax in axes:
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULT, "【07】消融与参数敏感性.png"), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("[完成] 第07步输出已保存。")


if __name__ == "__main__":
    main()
