# -*- coding: utf-8 -*-
"""
Created on Tue Feb 10 23:07:04 2026

@author: gzj0002
"""

import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (needed for 3D)

file_path = "C:\\Users\\gzj0002\\Box\\Research\\USS_Arizona\\Biomarker_ratios.xlsx"
sheet_name = "Sheet1"
col_id = "Sample_id"

df = pd.read_excel(file_path, sheet_name=sheet_name)
labels = df[col_id].astype(str).values

# -----------------------------
# Keep only numeric biomarker ratios
# -----------------------------
X = df.drop(columns=[col_id], errors="ignore")
X = X.select_dtypes(include=[np.number]).copy()

X = X.dropna(axis=1, how="all")
mask_good = ~X.isna().any(axis=1)
X = X.loc[mask_good].reset_index(drop=True)
labels = labels[mask_good.values]

# -----------------------------
# Group for coloring (Oil vs Sheen)
# -----------------------------
def group_from_label(s: str) -> str:
    s = s.strip().upper()
    if re.match(r"^O\d+", s):
        return "Oil"
    if re.match(r"^S\d+", s):
        return "Sheen"
    return "Other"

groups = np.array([group_from_label(s) for s in labels])

# -----------------------------
# Scale + PCA (3 components)
# -----------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=3, random_state=0)
PC = pca.fit_transform(X_scaled)

expl_var = pca.explained_variance_ratio_ * 100

# -----------------------------
# 3D Plot: PC1 vs PC2 vs PC3
# -----------------------------
fig = plt.figure(figsize=(6, 6))
ax = fig.add_subplot(111, projection="3d")

for g in np.unique(groups):
    idx = groups == g
    ax.scatter(
        PC[idx, 0],
        PC[idx, 1],
        PC[idx, 2],
        label=g,
        alpha=0.85
    )

# Add labels to each point
for x, y, z, lab in zip(PC[:, 0], PC[:, 1], PC[:, 2], labels):
    ax.text(x, y, z, lab, fontsize=8)

ax.set_xlabel(f"PC1 ({expl_var[0]:.1f}% var)")
ax.set_ylabel(f"PC2 ({expl_var[1]:.1f}% var)")

# Manually place PC3 label
fig.text(
    0.93, 0.5,
    f"PC3 ({expl_var[2]:.1f}% var)",
    va="center",
    rotation=-90,
    fontsize=12
)

ax.set_title("3D PCA of Biomarker Ratios (PC1–PC2–PC3)")
ax.legend()

plt.subplots_adjust(left=0.05, right=0.88, bottom=0.05, top=0.95)
plt.show()
