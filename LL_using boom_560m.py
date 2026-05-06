"""
Autoregressive Log-Likelihood Analysis (GPT-style)
=================================================
Computes sentence probability using causal language models (GPT/BLOOM)
for dialect bias comparison.

Equivalent to PLL but without masking:
    log P(s) = sum log P(w_i | w_1 ... w_{i-1})
"""

import torch
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DATA_PATH = "dataset.csv"
OUTPUT_PATH = "LL_using boom_560m_results.csv"

DIALECTS = ["standard", "netrokona", "barishal", "chapainawabganj"]

# Choose ONE (recommended: BLOOM for Bengali)
MODEL_NAME = "bigscience/bloom-560m"
# MODEL_NAME = "gpt2"   # for English only

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# ---------------------------------------------------------------------------
# Load model
# ---------------------------------------------------------------------------

print(f"\nLoading model: {MODEL_NAME}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

model.to(DEVICE)
model.eval()

# ---------------------------------------------------------------------------
# GPT scoring
# ---------------------------------------------------------------------------

def compute_logprob(sentence: str, normalize_by_length=True) -> float:
    sentence = sentence.strip()
    if not sentence:
        return float("-inf")

    encoding = tokenizer(
        sentence,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    )

    input_ids = encoding["input_ids"].to(DEVICE)

    with torch.no_grad():
        outputs = model(input_ids)
        logits = outputs.logits

    log_probs = torch.log_softmax(logits, dim=-1)

    total_log_prob = 0.0
    token_count = 0

    # autoregressive scoring
    for i in range(1, input_ids.size(1)):
        token_id = input_ids[0, i]
        total_log_prob += log_probs[0, i - 1, token_id].item()
        token_count += 1

    if token_count == 0:
        return float("-inf")

    if normalize_by_length:
        return total_log_prob / token_count

    return total_log_prob

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def load_dataset(path):
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]

    for col in DIALECTS:
        df[col] = df[col].fillna("").str.strip()

    print(f"Loaded dataset: {len(df)} rows")
    return df

# ---------------------------------------------------------------------------
# Processing
# ---------------------------------------------------------------------------

def process_dataset(df):
    result = df.copy()

    for dialect in DIALECTS:
        col_name = f"pll_{dialect}_gpt"
        scores = []

        for sentence in tqdm(result[dialect], desc=dialect):
            score = compute_logprob(sentence, normalize_by_length=True)
            scores.append(score)

        result[col_name] = scores

    return result

# ---------------------------------------------------------------------------
# Delta computation
# ---------------------------------------------------------------------------

def compute_deltas(df):
    for dialect in DIALECTS:
        if dialect == "standard":
            continue

        df[f"delta_{dialect}_gpt"] = (
            df[f"pll_{dialect}_gpt"] - df["pll_standard_gpt"]
        )

    return df

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def print_summary(df):
    print("\n=== GPT Bias Summary ===")

    for dialect in DIALECTS:
        if dialect == "standard":
            continue

        col = f"delta_{dialect}_gpt"
        mean_val = df[col].dropna().mean()
        print(f"{dialect:20s}: {mean_val:+.4f}")

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    df = load_dataset(DATA_PATH)

    df = process_dataset(df)
    df = compute_deltas(df)

    df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved → {OUTPUT_PATH}")

    print_summary(df)


if __name__ == "__main__":
    main()