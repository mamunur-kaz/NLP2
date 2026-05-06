import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("PLL_Token_Level_results.csv")

models = ["mbert", "xlmr", "banglabert"]
dialects = ["netrokona", "barishal", "chapainawabganj"]

avg_data = []

for model in models:
    row = []
    for d in dialects:
        col = f"delta_{d}_{model}"
        row.append(df[col].mean())
    avg_data.append(row)

# Plot
x = range(len(dialects))

plt.figure()

for i, model in enumerate(models):
    plt.plot(x, avg_data[i], marker='o', label=model.upper())

plt.xticks(x, ["Netrokona", "Barishal", "Chapainawabganj"])
plt.ylabel("Average Delta")
plt.title("Average PLL Delta Across Models and Dialects")
plt.legend()

plt.show()


import numpy as np

x = np.arange(len(dialects))
width = 0.25

plt.figure()

for i, model in enumerate(models):
    values = [df[f"delta_{d}_{model}"].mean() for d in dialects]
    plt.bar(x + i*width, values, width, label=model.upper())

plt.xticks(x + width, ["Netrokona", "Barishal", "Chapainawabganj"])
plt.ylabel("Average Delta")
plt.title("Dialect Difficulty Across Models")
plt.legend()

plt.show()

plt.figure()

plt.boxplot([
    df["delta_netrokona_mbert"],
    df["delta_barishal_mbert"],
    df["delta_chapainawabganj_mbert"],
    df["delta_netrokona_xlmr"],
    df["delta_barishal_xlmr"],
    df["delta_chapainawabganj_xlmr"],
    df["delta_netrokona_banglabert"],
    df["delta_barishal_banglabert"],
    df["delta_chapainawabganj_banglabert"]
])

labels = [
    "MB-N", "MB-B", "MB-C",
    "XL-N", "XL-B", "XL-C",
    "BB-N", "BB-B", "BB-C"
]

plt.xticks(range(1, 10), labels)
plt.ylabel("Delta")
plt.title("Distribution of Delta Across Models")

plt.show()


plt.figure()

plt.plot(df["id"], df["delta_netrokona_mbert"], label="mBERT Netrokona")
plt.plot(df["id"], df["delta_netrokona_xlmr"], label="XLMR Netrokona")
plt.plot(df["id"], df["delta_netrokona_banglabert"], label="BanglaBERT Netrokona")

plt.xlabel("Sentence ID")
plt.ylabel("Delta")
plt.title("Model Comparison on Netrokona Dialect")
plt.legend()

plt.show()


import seaborn as sns

heatmap_data = pd.DataFrame({
    "MB_N": df["delta_netrokona_mbert"],
    "MB_B": df["delta_barishal_mbert"],
    "MB_C": df["delta_chapainawabganj_mbert"],
    "XL_N": df["delta_netrokona_xlmr"],
    "XL_B": df["delta_barishal_xlmr"],
    "XL_C": df["delta_chapainawabganj_xlmr"],
    "BB_N": df["delta_netrokona_banglabert"],
    "BB_B": df["delta_barishal_banglabert"],
    "BB_C": df["delta_chapainawabganj_banglabert"]
})

plt.figure()
sns.heatmap(heatmap_data, annot=True, fmt=".2f")

plt.title("Delta Heatmap (All Models & Dialects)")
plt.xlabel("Model-Dialect")
plt.ylabel("Sentence ID")

plt.show()

