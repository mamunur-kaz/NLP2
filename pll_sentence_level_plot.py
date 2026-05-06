import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("pll_sentence_level_results.csv")

plt.figure()

plt.scatter(
    df["delta_netrokona_mbert"],
    df["ds_delta_netrokona_mbert"],
    label="Netrokona"
)

plt.scatter(
    df["delta_barishal_mbert"],
    df["ds_delta_barishal_mbert"],
    label="Barishal"
)

plt.scatter(
    df["delta_chapainawabganj_mbert"],
    df["ds_delta_chapainawabganj_mbert"],
    label="Chapainawabganj"
)

plt.xlabel("PLL Delta")
plt.ylabel("DS Delta")
plt.title("PLL vs DS Delta (mBERT)")
plt.legend()

plt.show()


dialects = ["netrokona", "barishal", "chapainawabganj"]
models = ["mbert", "xlmr", "banglabert"]

plt.figure()

for model in models:
    values = [df[f"ds_delta_{d}_{model}"].mean() for d in dialects]
    plt.plot(dialects, values, marker='o', label=model.upper())

plt.ylabel("Average DS Delta")
plt.title("Token-level Difficulty Across Models")
plt.legend()

plt.show()


plt.figure()

plt.scatter(
    df["delta_netrokona_mbert"],
    df["ds_delta_netrokona_mbert"],
    label="mBERT"
)

plt.scatter(
    df["delta_netrokona_xlmr"],
    df["ds_delta_netrokona_xlmr"],
    label="XLM-R"
)

plt.scatter(
    df["delta_netrokona_banglabert"],
    df["ds_delta_netrokona_banglabert"],
    label="BanglaBERT"
)

plt.xlabel("PLL Delta")
plt.ylabel("DS Delta")
plt.title("Model Comparison (Netrokona)")
plt.legend()

plt.show()


plt.figure()

plt.boxplot([
    df["ds_delta_netrokona_mbert"],
    df["ds_delta_barishal_mbert"],
    df["ds_delta_chapainawabganj_mbert"]
])

plt.xticks([1,2,3], ["Netrokona", "Barishal", "Chapai"])
plt.ylabel("DS Delta")
plt.title("Distribution of Token-level Differences (mBERT)")

plt.show()


import seaborn as sns

heatmap_data = df[[
    "delta_netrokona_mbert",
    "ds_delta_netrokona_mbert",
    "delta_barishal_mbert",
    "ds_delta_barishal_mbert"
]]

plt.figure()
sns.heatmap(heatmap_data, annot=True, fmt=".2f")

plt.title("PLL vs DS Comparison")

plt.show()

