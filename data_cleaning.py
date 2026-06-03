import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("sales_data.csv")

print("Original Dataset")
print(df)

# ---------------------------------
# 1. Handle Missing Values
# ---------------------------------

df['Sales'].fillna(df['Sales'].median(), inplace=True)

# ---------------------------------
# 2. Remove Duplicates
# ---------------------------------

df.drop_duplicates(inplace=True)

# ---------------------------------
# 3. Detect & Remove Outliers
# ---------------------------------

Q1 = df['Sales'].quantile(0.25)
Q3 = df['Sales'].quantile(0.75)

IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

df = df[(df['Sales'] >= lower) &
        (df['Sales'] <= upper)]

# ---------------------------------
# Save Cleaned Data
# ---------------------------------

df.to_csv("cleaned_data.csv", index=False)

print("\nCleaned Dataset")
print(df)

# ---------------------------------
# Visualization 1
# Sales Distribution
# ---------------------------------

plt.figure(figsize=(8,5))
sns.histplot(df['Sales'], bins=10, kde=True)
plt.title("Sales Distribution")
plt.savefig("sales_distribution.png")
plt.show()

# ---------------------------------
# Visualization 2
# Category Sales
# ---------------------------------

plt.figure(figsize=(8,5))
sns.barplot(
    x='Category',
    y='Sales',
    data=df
)
plt.title("Category-wise Sales")
plt.savefig("category_sales.png")
plt.show()

# ---------------------------------
# Visualization 3
# Correlation Heatmap
# ---------------------------------

plt.figure(figsize=(8,5))
sns.heatmap(
    df[['Sales','Profit','Quantity']].corr(),
    annot=True,
    cmap='coolwarm'
)
plt.title("Correlation Heatmap")
plt.savefig("correlation_heatmap.png")
plt.show()

print("\nProject Completed Successfully!")