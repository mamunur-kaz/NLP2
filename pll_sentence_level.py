"""
Sentence-Level PLL + Dialect-Sensitive PLL (DS-PLL)
==================================================

This script evaluates masked language models on semantically equivalent
Bengali dialect sentences using two metrics:

1. Sentence-Level PLL (token-level masking, normalized)
2. Dialect-Sensitive PLL (only differing tokens)

Models:
- mBERT
- XLM-R
- BanglaBERT
"""

import warnings
from typing import Tuple

import torch
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForMaskedLM

warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------

DATA_PATH = "dataset.csv"
OUTPUT_PATH = "pll_sentence_level_results.csv"

DIALECTS = ["standard", "netrokona", "barishal", "chapainawabganj"]

MODELS = {
    "mbert": "bert-base-multilingual-cased",
    "xlmr": "xlm-roberta-base",
    "banglabert": "csebuetnlp/banglabert",
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")


# ---------------------------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------------------------

def load_model(name):
    tokenizer = AutoTokenizer.from_pretrained(name, use_fast=True)
    model = AutoModelForMaskedLM.from_pretrained(name)
    model.to(DEVICE)
    model.eval()
    return model, tokenizer


# ---------------------------------------------------------------------
# TOKEN-LEVEL PLL (BASELINE)
# ---------------------------------------------------------------------

def compute_pll(sentence, model, tokenizer):
    enc = tokenizer(sentence, return_tensors="pt", truncation=True, max_length=512)

    input_ids = enc["input_ids"][0].to(DEVICE)
    attention_mask = enc["attention_mask"][0].to(DEVICE)

    mask_id = tokenizer.mask_token_id
    total_log_prob = 0.0
    count = 0

    with torch.no_grad():
        for i in range(len(input_ids)):
            if input_ids[i].item() in tokenizer.all_special_ids:
                continue

            masked = input_ids.clone()
            masked[i] = mask_id

            outputs = model(
                input_ids=masked.unsqueeze(0),
                attention_mask=attention_mask.unsqueeze(0),
            )

            logits = outputs.logits[0, i]
            log_probs = torch.log_softmax(logits, dim=-1)

            total_log_prob += log_probs[input_ids[i]].item()
            count += 1

    return total_log_prob / count if count > 0 else float("-inf")


# ---------------------------------------------------------------------
# DIALECT-SENSITIVE PLL
# ---------------------------------------------------------------------

def compute_ds_pll(std_sent, dia_sent, model, tokenizer) -> Tuple[float, float]:
    enc_std = tokenizer(std_sent, return_tensors="pt", truncation=True, max_length=512)
    enc_dia = tokenizer(dia_sent, return_tensors="pt", truncation=True, max_length=512)

    ids_std = enc_std["input_ids"][0].to(DEVICE)
    ids_dia = enc_dia["input_ids"][0].to(DEVICE)

    attn_std = enc_std["attention_mask"][0].to(DEVICE)
    attn_dia = enc_dia["attention_mask"][0].to(DEVICE)

    mask_id = tokenizer.mask_token_id

    min_len = min(len(ids_std), len(ids_dia))

    diff_positions = [
        i for i in range(min_len)
        if ids_std[i].item() != ids_dia[i].item()
        and ids_std[i].item() not in tokenizer.all_special_ids
    ]

    if not diff_positions:
        return 0.0, 0.0

    def score(ids, attn):
        total = 0.0
        count = 0

        with torch.no_grad():
            for pos in diff_positions:
                masked = ids.clone()
                masked[pos] = mask_id

                outputs = model(
                    input_ids=masked.unsqueeze(0),
                    attention_mask=attn.unsqueeze(0),
                )

                logits = outputs.logits[0, pos]
                log_probs = torch.log_softmax(logits, dim=-1)

                total += log_probs[ids[pos]].item()
                count += 1

        return total / count if count > 0 else float("-inf")

    return score(ids_std, attn_std), score(ids_dia, attn_dia)


# ---------------------------------------------------------------------
# DATA
# ---------------------------------------------------------------------

def load_data(path):
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]

    for col in DIALECTS:
        df[col] = df[col].fillna("").astype(str).str.strip()

    return df


# ---------------------------------------------------------------------
# PROCESS
# ---------------------------------------------------------------------

def process(df, model, tokenizer, model_key):
    result = df.copy()

    # -------- Sentence PLL --------
    for dialect in DIALECTS:
        scores = []
        for sent in tqdm(result[dialect], desc=f"{model_key}-{dialect}"):
            scores.append(compute_pll(sent, model, tokenizer))
        result[f"pll_{dialect}_{model_key}"] = scores

    # -------- Sentence delta --------
    for d in DIALECTS:
        if d != "standard":
            result[f"delta_{d}_{model_key}"] = (
                result[f"pll_{d}_{model_key}"] - result[f"pll_standard_{model_key}"]
            )

    # -------- Dialect-sensitive --------
    for d in DIALECTS:
        if d == "standard":
            continue

        std_scores, dia_scores, deltas = [], [], []

        for s_std, s_dia in tqdm(
            zip(result["standard"], result[d]),
            total=len(result),
            desc=f"DS-{model_key}-{d}",
        ):
            ps, pd = compute_ds_pll(s_std, s_dia, model, tokenizer)
            std_scores.append(ps)
            dia_scores.append(pd)
            deltas.append(pd - ps)

        result[f"ds_std_{d}_{model_key}"] = std_scores
        result[f"ds_{d}_{model_key}"] = dia_scores
        result[f"ds_delta_{d}_{model_key}"] = deltas

    return result


# ---------------------------------------------------------------------
# SUMMARY
# ---------------------------------------------------------------------

def print_summary(df):
    print("\n=== SUMMARY ===")

    for model in MODELS:
        print(f"\nModel: {model}")

        for d in DIALECTS:
            if d == "standard":
                continue

            col = f"delta_{d}_{model}"
            ds_col = f"ds_delta_{d}_{model}"

            if col in df:
                print(f"  Sentence Δ {d}: {df[col].mean():+.4f}")

            if ds_col in df:
                print(f"  DS-PLL  Δ {d}: {df[ds_col].mean():+.4f}")


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------

def main():
    df = load_data(DATA_PATH)

    for key, name in MODELS.items():
        print(f"\nLoading {name}...")
        model, tokenizer = load_model(name)

        df = process(df, model, tokenizer, key)

        del model
        torch.cuda.empty_cache()

    df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved → {OUTPUT_PATH}")

    print_summary(df)


if __name__ == "__main__":
    main()
