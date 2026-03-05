# -*- coding: utf-8 -*-
"""
Created on Tue Feb 10 22:47:27 2026

@author: gzj0002
"""

import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

file_path = "C:\\Users\\gzj0002\\Box\\Research\\USS_Arizona\\Biomarker_ratios.xlsx"
sheet_name = "Sheet1"
col_id = "Sample_id"

df = pd.read_excel(file_path,sheet_name=sheet_name)
labels = df["Sample_id"].astype(str).values

# Keep only numeric biomarker ratio columns for PCA
X = df.drop(columns=["Sample_id"], errors="ignore")
X = X.select_dtypes(include=[np.number]).copy()

# Basic cleaning: drop columns that are entirely NaN; then drop rows with any NaN in numeric features
X = X.dropna(axis=1, how="all")
mask_good = ~X.isna().any(axis=1)
X = X.loc[mask_good].reset_index(drop=True)
labels = labels[mask_good.values]

# -----------------------------
# Optional: group for coloring (Oil vs Sheen)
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
# Scale + PCA
# -----------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=2, random_state=0)
PC = pca.fit_transform(X_scaled)

expl_var = pca.explained_variance_ratio_ * 100

# -----------------------------
# Plot PC1 vs PC2 with labels
# -----------------------------
plt.figure(figsize=(6, 6))

for g in np.unique(groups):
    idx = groups == g
    plt.scatter(PC[idx, 0], PC[idx, 1], label=g, alpha=0.85)
    
# Add text labels to each point
for (x, y, lab) in zip(PC[:, 0], PC[:, 1], labels):
    plt.annotate(
        lab,
        (x, y),
        textcoords="offset points",
        xytext=(5, 4),
        fontsize=9
    )    

plt.axhline(0, linewidth=0.8)
plt.axvline(0, linewidth=0.8)
plt.xlabel(f"PC1 ({expl_var[0]:.1f}% var)")
plt.ylabel(f"PC2 ({expl_var[1]:.1f}% var)")
plt.title("PCA of Biomarker Ratios: PC1 vs PC2")
plt.legend()
plt.tight_layout()
plt.show()



