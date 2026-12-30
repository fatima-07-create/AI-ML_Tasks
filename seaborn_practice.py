"""
Seaborn Practice Codes
Simple, clean examples covering basics, distributions, categorical,
relational, and matrix/multi-plot views.
"""

import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

# ==========================================
# 1. SEABORN BASICS
# ==========================================

# Set theme, color palette, and context (paper, notebook, talk, poster)
sns.set_theme(style="whitegrid", palette="muted", context="notebook")

# Load built-in datasets as Pandas DataFrames
tips = sns.load_dataset("tips")
iris = sns.load_dataset("iris")
fmri = sns.load_dataset("fmri")

print(tips.head())


# ==========================================
# 2. DISTRIBUTION PLOTS
# ==========================================

# Histogram (histplot) with KDE curve
plt.figure(figsize=(6, 4))
sns.histplot(data=tips, x="total_bill", kde=True)
plt.title("Histplot: Total Bill Distribution")
plt.show()

# Kernel Density Estimate (kdeplot)
plt.figure(figsize=(6, 4))
sns.kdeplot(data=tips, x="total_bill", hue="sex", fill=True)
plt.title("KDE Plot: Total Bill by Sex")
plt.show()

# Empirical Cumulative Distribution (ecdfplot)
plt.figure(figsize=(6, 4))
sns.ecdfplot(data=tips, x="total_bill", hue="time")
plt.title("ECDF Plot: Total Bill by Time")
plt.show()

# Rug plot (shows individual observations along an axis)
plt.figure(figsize=(6, 4))
sns.kdeplot(data=tips, x="total_bill")
sns.rugplot(data=tips, x="total_bill", color="red")
plt.title("Rug Plot with KDE")
plt.show()


# ==========================================
# 3. CATEGORICAL PLOTS
# ==========================================

# Boxplot (median, quartiles, outliers)
plt.figure(figsize=(6, 4))
sns.boxplot(data=tips, x="day", y="total_bill", hue="smoker")
plt.title("Boxplot: Total Bill by Day & Smoker")
plt.show()

# Violinplot (boxplot + KDE distribution)
plt.figure(figsize=(6, 4))
sns.violinplot(data=tips, x="day", y="total_bill", hue="sex", split=True)
plt.title("Violinplot: Total Bill by Day & Sex")
plt.show()

# Stripplot (all data points with slight jitter)
plt.figure(figsize=(6, 4))
sns.stripplot(data=tips, x="day", y="total_bill", jitter=True)
plt.title("Stripplot: Total Bill by Day")
plt.show()

# Swarmplot (non-overlapping points)
plt.figure(figsize=(6, 4))
sns.swarmplot(data=tips, x="day", y="total_bill", hue="sex")
plt.title("Swarmplot: Total Bill by Day")
plt.show()

# Barplot (mean + confidence interval)
plt.figure(figsize=(6, 4))
sns.barplot(data=tips, x="day", y="total_bill")
plt.title("Barplot: Average Total Bill by Day")
plt.show()

# Countplot (frequency of each category)
plt.figure(figsize=(6, 4))
sns.countplot(data=tips, x="day", hue="sex")
plt.title("Countplot: Number of Visits by Day")
plt.show()


# ==========================================
# 4. RELATIONAL PLOTS
# ==========================================

# Scatterplot with hue, size, and style encodings
plt.figure(figsize=(7, 5))
sns.scatterplot(
    data=tips,
    x="total_bill",
    y="tip",
    hue="time",
    size="size",
    style="smoker"
)
plt.title("Scatterplot: Total Bill vs Tip")
plt.show()

# Lineplot with hue and style
plt.figure(figsize=(7, 5))
sns.lineplot(
    data=fmri,
    x="timepoint",
    y="signal",
    hue="event",
    style="region"
)
plt.title("Lineplot: FMRI Signal Over Time")
plt.show()


# ==========================================
# 5. MATRIX & MULTI-PLOT VIEWS
# ==========================================

# Heatmap (Correlation Matrix)
plt.figure(figsize=(6, 5))
corr_matrix = iris.corr(numeric_only=True)
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Heatmap: Iris Correlation Matrix")
plt.show()

# Pairplot (all pairwise relationships)
sns.pairplot(iris, hue="species")
plt.suptitle("Pairplot: Iris Dataset", y=1.02)
plt.show()

# FacetGrid (grid of subplots split by categories)
g = sns.FacetGrid(tips, col="time", row="smoker")
g.map(sns.histplot, "total_bill")
plt.show()

# JointGrid (bivariate plot + marginal distributions)
j = sns.JointGrid(data=tips, x="total_bill", y="tip")
j.plot(sns.scatterplot, sns.histplot)
plt.show()
