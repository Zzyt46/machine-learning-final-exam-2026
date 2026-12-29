# -*- coding: utf-8 -*-

"""
【02】异常值处理、标准化与数据集划分
功能：对第01步产出的客户级 RFM 数据做 IQR 异常值剔除、StandardScaler 标准化，
      并按 7:3 分层划分训练集/测试集（后续实验统一使用 5 折交叉验证）。
输出：data/【02】标准化RFM数据.xlsx、data/【02】异常处理统计.xlsx
运行：python 【02】异常值处理标准化与划分.py
"""
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA = "./data/"
os.makedirs(DATA, exist_ok=True)
FEATURES = ["R", "F", "M"]


def save_xlsx(df, path):
    """保存表格"""
    df.to_excel(path, index=False)


def main():
    rfm = pd.read_excel(os.path.join(DATA, "【01】RFM客户数据.xlsx"))
    n_before = len(rfm)
    print(f"[输入] 客户数 {n_before:,}")

    # IQR 异常值处理
    mask = pd.Series(True, index=rfm.index)
    bounds = []
    for col in FEATURES:
        q1, q3 = rfm[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        bounds.append([col, round(q1, 2), round(q3, 2), round(lo, 2), round(hi, 2),
                       int(((rfm[col] < lo) | (rfm[col] > hi)).sum())])
        mask &= rfm[col].between(lo, hi)
    clean = rfm.loc[mask].copy().reset_index(drop=True)
    print(f"[IQR] 保留 {len(clean):,} 个客户，剔除 {n_before-len(clean):,} 个异常客户")

    # 标准化
    scaler = StandardScaler()
    scaled = scaler.fit_transform(clean[FEATURES])
    for i, col in enumerate(FEATURES):
        clean[f"{col}_z"] = scaled[:, i]
    print("[标准化] 均值≈0、标准差≈1，消除金额量纲对距离/PCA的主导")

    #  7:3 分层划分
    train_idx, test_idx = train_test_split(
        clean.index, test_size=0.30, random_state=42, stratify=clean["标签"])
    clean["数据集划分"] = "训练"
    clean.loc[test_idx, "数据集划分"] = "测试"
    print(f"[划分] 训练 {len(train_idx):,}，测试 {len(test_idx):,}")
    print("[标签分布]\n", clean.groupby(["数据集划分", "标签名称"]).size().unstack(fill_value=0))

    stats = [[c, q1, q3, lo, hi, cnt] for c, q1, q3, lo, hi, cnt in bounds]
    stats.append(["合计剔除", "-", "-", "-", "-", n_before - len(clean)])
    save_xlsx(pd.DataFrame(stats, columns=["特征", "Q1", "Q3", "下界", "上界", "异常样本数"]),
              os.path.join(DATA, "【02】异常处理统计.xlsx"))
    save_xlsx(clean, os.path.join(DATA, "【02】标准化RFM数据.xlsx"))
    print("[完成] 第02步输出已保存。")


if __name__ == "__main__":
    main()
