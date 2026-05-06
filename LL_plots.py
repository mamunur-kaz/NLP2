import pandas as pd
import matplotlib.pyplot as plt

# Load CSV
df = pd.read_csv("LL_using boom_560m_results.csv")

# Plot
plt.figure()
plt.plot(df["id"], df["delta_netrokona_gpt"], marker='o', label="Netrokona")
plt.plot(df["id"], df["delta_barishal_gpt"], marker='o', label="Barishal")
plt.plot(df["id"], df["delta_chapainawabganj_gpt"], marker='o', label="Chapainawabganj")

plt.xlabel("Sentence ID")
plt.ylabel("Delta (PLL difference)")
plt.title("Delta Comparison Across Dialects")
plt.legend()
plt.grid()

plt.show()


plt.figure()

plt.plot(df["id"], df["pll_standard_gpt"], marker='o', label="Standard")
plt.plot(df["id"], df["pll_netrokona_gpt"], marker='o', label="Netrokona")
plt.plot(df["id"], df["pll_barishal_gpt"], marker='o', label="Barishal")
plt.plot(df["id"], df["pll_chapainawabganj_gpt"], marker='o', label="Chapainawabganj")

plt.xlabel("Sentence ID")
plt.ylabel("PLL Score")
plt.title("PLL Scores Across Dialects")
plt.legend()
plt.grid()

plt.show()


avg_deltas = [
    df["delta_netrokona_gpt"].mean(),
    df["delta_barishal_gpt"].mean(),
    df["delta_chapainawabganj_gpt"].mean()
]

labels = ["Netrokona", "Barishal", "Chapainawabganj"]

plt.figure()
plt.bar(labels, avg_deltas)

plt.ylabel("Average Delta")
plt.title("Average PLL Difference by Dialect")

plt.show()


plt.figure()

plt.boxplot([
    df["delta_netrokona_gpt"],
    df["delta_barishal_gpt"],
    df["delta_chapainawabganj_gpt"]
], labels=["Netrokona", "Barishal", "Chapainawabganj"])

plt.ylabel("Delta")
plt.title("Distribution of Delta Values")

plt.show()

import seaborn as sns

heatmap_data = df[[
    "delta_netrokona_gpt",
    "delta_barishal_gpt",
    "delta_chapainawabganj_gpt"
]]

plt.figure()
sns.heatmap(heatmap_data, annot=True, fmt=".2f", cmap="coolwarm")

plt.title("Delta Heatmap Across Sentences")
plt.xlabel("Dialect")
plt.ylabel("Sentence ID")

plt.show()





