# -*- coding: utf-8 -*-

"""
【01】数据清洗与 RFM 客户特征构建
功能：读取 data/online_retail_II.xlsx 的两个子表并合并，按《数据集特征》要求清洗脏数据，
      计算客户级 RFM 特征，并用 RFM 业务评分规则标定三分类标签（0低价值/1潜力/2高价值）。
输出：data/【01】RFM客户数据.xlsx、data/【01】清洗统计.xlsx
      result/【01】RFM特征分布.png
运行：python 【01】数据清洗与RFM构建.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = "./data/"
RESULT = "./result/"
os.makedirs(DATA, exist_ok=True)
os.makedirs(RESULT, exist_ok=True)
RAW = os.path.join(DATA, "online_retail_II.xlsx")

plt.rcParams.update({
    "font.sans-serif": ["SimHei", "Microsoft YaHei"],
    "axes.unicode_minus": False,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": "#555555", "axes.linewidth": 0.9,
    "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.labelsize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "legend.fontsize": 10, "legend.frameon": False,
    "axes.grid": True, "grid.color": "#E4E9F0", "grid.linestyle": "--", "grid.linewidth": 0.7,
    "figure.dpi": 120,
})
C_PRIMARY = "#1F4E79"   # 深蓝（主）
C_SECOND  = "#4E79A7"   # 中蓝
C_LIGHT   = "#9DC3E6"   # 浅蓝
C_ORANGE  = "#C55A11"   # 橙（强调）
C_GRAY    = "#8C8C8C"   # 灰（对照）
C_GREEN   = "#548235"   # 绿


def save_xlsx(df, path):
    """保存表格"""
    df.to_excel(path, index=False)


def main():
    # 1. 读取两个子表并合并
    sheets = pd.read_excel(RAW, sheet_name=None, engine="openpyxl")
    df_list = []
    for name, part in sheets.items():
        part = part.copy()
        part["来源子表"] = name
        df_list.append(part)
        print(f"[读取] {name}: {len(part):,} 行")
    df = pd.concat(df_list, ignore_index=True)
    n_raw = len(df)
    print(f"[合并] 原始总行数: {n_raw:,}")

    stats = []
    stats.append(["0.原始数据合并", n_raw, "-", "两个子表字段完全一致，纵向合并"])

    # 2. 逐步清洗（每一步记录删除量）
    def record(step, before, after, why):
        stats.append([step, before, after, f"删除 {before-after:,} 行；{why}"])

    before = len(df)
    df["Invoice"] = df["Invoice"].astype(str)
    mask_cancel = df["Invoice"].str.upper().str.startswith("C")
    df = df.loc[~mask_cancel].copy()
    record("1.剔除取消单(Invoice以C开头)", before, len(df), "取消单不产生有效消费")

    before = len(df)
    df = df.loc[pd.to_numeric(df["Quantity"], errors="coerce") > 0].copy()
    record("2.剔除数量<=0(退货)", before, len(df), "退货会让消费频次/金额变负")

    before = len(df)
    df = df.loc[pd.to_numeric(df["Price"], errors="coerce") > 0].copy()
    record("3.剔除单价<=0(赠品/坏数据)", before, len(df), "单价为0或负不是有效交易")

    before = len(df)
    df = df.loc[df["Customer ID"].notna()].copy()
    df["Customer ID"] = df["Customer ID"].astype(int).astype(str)
    record("4.剔除客户编号缺失", before, len(df), "没有客户ID无法归集RFM")

    before = len(df)
    df = df.drop_duplicates(subset=["Invoice", "StockCode", "InvoiceDate", "Quantity", "Price", "Customer ID"])
    record("5.剔除整行重复", before, len(df), "重复记录会虚增消费金额")

    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df["Amount"] = df["Quantity"] * df["Price"]
    print(f"[清洗] 有效交易记录: {len(df):,} 行，独立客户 {df['Customer ID'].nunique():,} 个")

    # 3. 构造客户级 RFM
    ref_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)
    rfm = df.groupby("Customer ID").agg(
        R=("InvoiceDate", lambda s: (ref_date - s.max()).days),
        F=("Invoice", "nunique"),
        M=("Amount", "sum"),
    ).reset_index()
    rfm["M"] = rfm["M"].round(2)
    print(f"[RFM] 客户数 {len(rfm):,}，观察截止日 {ref_date.date()}")

    # 4. RFM 业务评分 → 三分类标签
    # R 越小越好；F、M 越大越好。用 rank 打散并列值后再做等频分箱，避免边界重复。
    rfm["R_score"] = pd.qcut(rfm["R"].rank(method="first"), 3, labels=[3, 2, 1]).astype(int)
    rfm["F_score"] = pd.qcut(rfm["F"].rank(method="first"), 3, labels=[1, 2, 3]).astype(int)
    rfm["M_score"] = pd.qcut(rfm["M"].rank(method="first"), 3, labels=[1, 2, 3]).astype(int)
    rfm["RFM总分"] = rfm["R_score"] + rfm["F_score"] + rfm["M_score"]
    rfm["标签"] = pd.cut(rfm["RFM总分"], bins=[0, 4, 6, 9], labels=[0, 1, 2]).astype(int)
    rfm["标签名称"] = rfm["标签"].map({0: "低价值客户", 1: "潜力客户", 2: "高价值客户"})

    dist = rfm["标签名称"].value_counts().reindex(["低价值客户", "潜力客户", "高价值客户"]).fillna(0).astype(int)
    stats.append(["6.标签分布", len(rfm), "-", "；".join(f"{k}:{v}人({v/len(rfm):.1%})" for k, v in dist.items())])
    stats.append(["7.观察截止日", "-", str(ref_date.date()), "R = 截止日 - 最近一次消费日期"])

    # 5. 保存
    save_xlsx(rfm, os.path.join(DATA, "【01】RFM客户数据.xlsx"))
    save_xlsx(pd.DataFrame(stats, columns=["清洗步骤", "处理前行数", "处理后行数", "说明"]),
              os.path.join(DATA, "【01】清洗统计.xlsx"))

    # 6. 绘图
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    panels = [
        ("R", "R 最近消费间隔（天）", None),
        ("F", "F 消费频次（次）", 0.99),
        ("M", "M 累计消费金额（元）", 0.99),
    ]
    for ax, (col, title, qcut) in zip(axes, panels):
        series = rfm[col]
        ax.hist(series, bins=50, color=C_SECOND, alpha=0.9, edgecolor="white", linewidth=0.4)
        med = series.median()
        ax.axvline(med, color=C_ORANGE, ls="--", lw=1.8, zorder=3,
                   label=f"中位数 {med:,.1f}")
        if qcut is not None:
            hi = series.quantile(qcut)
            ax.set_xlim(series.min(), hi)
            ax.text(0.97, 0.90, f"横轴截断至 P{int(qcut*100)}", transform=ax.transAxes,
                    ha="right", va="top", fontsize=9, color="#555555")
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("数值"); ax.set_ylabel("客户数")
        ax.legend(loc="upper right", fontsize=9)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.suptitle("清洗后 RFM 三项特征分布（均呈明显右偏）", fontsize=15, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULT, "【01】RFM特征分布.png"), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    for s in stats:
        print("[统计]", " | ".join(str(x) for x in s))
    print("[完成] 第01步输出已保存。")


if __name__ == "__main__":
    main()
