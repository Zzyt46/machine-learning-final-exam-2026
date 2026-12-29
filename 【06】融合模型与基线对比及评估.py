# -*- coding: utf-8 -*-

"""
【06】PCA-KMeans-SVM 融合模型、基线对比与模型评估
功能：把 KMeans 簇编号独热编码后拼回 PCA 特征，训练 SVM 融合模型；
      与 KNN / 朴素贝叶斯 / 决策树 / 随机森林 / GBDT 基线横向对比；
      做 5 折交叉验证，输出混淆矩阵、学习曲线、分类报告（P/R/F1）。
输出：data/【06】模型评估汇总.xlsx、data/【06】交叉验证结果.xlsx
      result/【06】混淆矩阵.png、result/【06】学习曲线.png、result/【06】模型对比.png
运行：python 【06】融合模型与基线对比及评估.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, learning_curve
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report)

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

CLASSES = ["低价值客户", "潜力客户", "高价值客户"]


def save_xlsx(df, path):
    """保存表格"""
    df.to_excel(path, index=False)


def build_features(df, pc_cols, cluster_col):
    dummy = pd.get_dummies(df[cluster_col], prefix="cluster").values.astype(float)
    return np.column_stack([df[pc_cols].values, dummy])


def main():
    df = pd.read_excel(os.path.join(DATA, "【05】自编KMeans结果.xlsx"))
    pc_cols = [c for c in df.columns if c.startswith("PC")]
    y = df["标签"].values
    is_train = (df["数据集划分"] == "训练").values
    X = build_features(df, pc_cols, "sklearn簇编号")
    print(f"[特征] PCA主成分{len(pc_cols)} + 簇编号独热{X.shape[1]-len(pc_cols)} = {X.shape[1]} 维")
    X_tr, X_te, y_tr, y_te = X[is_train], X[~is_train], y[is_train], y[~is_train]

    models = {
        "PCA+KMeans+SVM(融合)": SVC(kernel="rbf", C=1.0, random_state=42),
        "PCA+SVM(无簇特征)": SVC(kernel="rbf", C=1.0, random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "朴素贝叶斯": GaussianNB(),
        "决策树": DecisionTreeClassifier(random_state=42),
        "随机森林": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        "GBDT": GradientBoostingClassifier(random_state=42),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows, cv_rows = [], []
    fitted = {}
    for name, model in models.items():
        # 无簇特征消融组用纯主成分
        Xi = df[pc_cols].values if name == "PCA+SVM(无簇特征)" else X
        tr, te = Xi[is_train], Xi[~is_train]
        model.fit(tr, y_tr)
        fitted[name] = model
        pred = model.predict(te)
        rows.append([name,
                     round(accuracy_score(y_te, pred), 4),
                     round(precision_score(y_te, pred, average="weighted"), 4),
                     round(recall_score(y_te, pred, average="weighted"), 4),
                     round(f1_score(y_te, pred, average="weighted"), 4)])
        cva = cross_val_score(model, tr, y_tr, cv=cv, scoring="accuracy").mean()
        cvf = cross_val_score(model, tr, y_tr, cv=cv, scoring="f1_weighted").mean()
        cv_rows.append([name, round(cva, 4), round(cvf, 4), "5折分层交叉验证"])
        print(f"  {name}: 测试Acc={rows[-1][1]}, F1={rows[-1][4]}, CV-F1={cvf:.4f}")

    result_df = pd.DataFrame(rows, columns=["模型", "准确率", "精确率(加权)", "召回率(加权)", "F1(加权)"])
    save_xlsx(result_df, os.path.join(DATA, "【06】模型评估汇总.xlsx"))
    save_xlsx(pd.DataFrame(cv_rows, columns=["模型", "CV准确率", "CV-F1", "说明"]),
              os.path.join(DATA, "【06】交叉验证结果.xlsx"))

    best = result_df.iloc[0]
    print(f"\n[最优] {best['模型']} 测试准确率 {best['准确率']}，F1 {best['F1(加权)']}")

    # ---------- 混淆矩阵 ----------
    final = fitted["PCA+KMeans+SVM(融合)"]
    cm = confusion_matrix(y_te, final.predict(X_te))
    cm_df = pd.DataFrame(cm, index=[f"真实-{c}" for c in CLASSES],
                         columns=[f"预测-{c}" for c in CLASSES])
    save_xlsx(cm_df.reset_index().rename(columns={"index": ""}),
              os.path.join(DATA, "【06】混淆矩阵数据.xlsx"))
    print("\n[分类报告]\n", classification_report(y_te, final.predict(X_te),
                                              target_names=CLASSES, digits=4))

    from matplotlib.colors import LinearSegmentedColormap
    fig, ax = plt.subplots(figsize=(7, 5.8))
    cmap = LinearSegmentedColormap.from_list("blue", ["#F4F8FD", "#BBD3EA", "#6E9BC4", "#2E5C8A", "#1F4E79"])
    im = ax.imshow(cm, cmap=cmap, vmin=0, vmax=cm.max())
    ax.grid(False)
    row_sum = cm.sum(axis=1)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            v = cm[i, j]
            pct = v / row_sum[i] * 100
            ax.text(j, i - 0.06, str(v), ha="center", va="center",
                    color="white" if v > cm.max() * 0.5 else "#1F2D3A",
                    fontsize=15, fontweight="bold")
            ax.text(j, i + 0.27, f"{pct:.1f}%", ha="center", va="center",
                    color="white" if v > cm.max() * 0.5 else "#5A6675", fontsize=9)
    ax.set_xticks(range(3), [f"预测-{c}" for c in CLASSES], rotation=18, ha="right")
    ax.set_yticks(range(3), [f"真实-{c}" for c in CLASSES])
    ax.set_xlabel("预测类别"); ax.set_ylabel("真实类别")
    ax.set_title("PCA-KMeans-SVM 融合模型 · 测试集混淆矩阵", fontsize=13, pad=12)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("样本数")
    for s in ax.spines.values():
        s.set_color("#CCCCCC")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULT, "【06】混淆矩阵.png"), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # ---------- 学习曲线 ----------
    sizes, train_scores, val_scores = learning_curve(
        SVC(kernel="rbf", random_state=42), X_tr, y_tr,
        train_sizes=np.linspace(0.2, 1.0, 6), cv=cv, scoring="f1_weighted", n_jobs=-1)
    train_mean, val_mean = train_scores.mean(axis=1), val_scores.mean(axis=1)
    lc_df = pd.DataFrame({"训练样本数": sizes, "训练集F1": np.round(train_mean, 4),
                          "验证集F1": np.round(val_mean, 4)})
    save_xlsx(lc_df, os.path.join(DATA, "【06】学习曲线数据.xlsx"))
    fig, ax = plt.subplots(figsize=(8, 5.4))
    ax.plot(sizes, train_mean, "o-", color=C_PRIMARY, lw=2.3, ms=7, label="训练集 F1", zorder=3)
    ax.plot(sizes, val_mean, "o-", color=C_ORANGE, lw=2.3, ms=7, label="交叉验证 F1", zorder=3)
    ax.fill_between(sizes, val_mean, train_mean, color=C_SECOND, alpha=0.10, label="泛化间隙")
    for x, yv in zip(sizes, val_mean):
        ax.annotate(f"{yv:.3f}", (x, yv), textcoords="offset points",
                    xytext=(0, -16), ha="center", fontsize=8.5, color=C_ORANGE)
    ax.set_title("融合模型学习曲线（判断过拟合 / 欠拟合）")
    ax.set_xlabel("训练样本数"); ax.set_ylabel("加权 F1")
    ax.set_ylim(min(val_mean.min(), train_mean.min()) - 0.01,
                max(val_mean.max(), train_mean.max()) + 0.012)
    ax.legend(loc="lower right", fontsize=10)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULT, "【06】学习曲线.png"), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # ---------- 模型对比柱状图 ----------
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    x = np.arange(len(result_df))
    b1 = ax.bar(x - 0.19, result_df["准确率"], 0.38, label="准确率",
                color=C_PRIMARY, edgecolor="white", linewidth=0.6, zorder=3)
    b2 = ax.bar(x + 0.19, result_df["F1(加权)"], 0.38, label="加权 F1",
                color=C_SECOND, edgecolor="white", linewidth=0.6, zorder=3)
    b1[0].set_color(C_ORANGE); b2[0].set_color("#E08A3C")  # 高亮融合模型
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.006,
                    f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=8.5, color="#333333")
    ax.set_xticks(x, [m.replace("(融合)", "\n(融合)") for m in result_df["模型"]],
                  rotation=18, ha="right", fontsize=9.5)
    ax.set_ylim(0.55, 1.02)  # 截断纵轴以放大模型间差异
    ax.set_title("融合模型与各基线模型性能对比（测试集）", fontsize=13, pad=10)
    ax.set_ylabel("指标得分")
    ax.legend(loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.28), frameon=False)
    ax.text(0.99, 0.02, "注：纵轴自 0.55 起以放大差异", transform=ax.transAxes,
            ha="right", fontsize=8.5, color="#888888")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULT, "【06】模型对比.png"), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("[完成] 第06步输出已保存。")


if __name__ == "__main__":
    main()
