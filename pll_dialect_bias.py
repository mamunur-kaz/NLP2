"""
Pseudo Log-Likelihood (PLL) Analysis of Bengali Regional Dialect Bias
======================================================================
Evaluates three masked language models (mBERT, XLM-R, BanglaBERT) on
semantically equivalent sentences across Bengali dialects and measures
how well each model assigns probability to dialect variants vs. standard.
"""

import os
import math
import warnings
from typing import Optional, Tuple

import torch
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForMaskedLM

warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

HF_TOKEN: str = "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"
DATA_PATH: str = "dataset.csv"
OUTPUT_PATH: str = "pll_results.csv"

# Dialects to evaluate (barishal omitted – no data)
DIALECTS: list[str] = ["standard", "netrokona", "chapainawabganj"]

MODEL_CONFIGS: dict[str, str] = {
    "mbert":      "bert-base-multilingual-cased",
    "xlmr":       "xlm-roberta-base",
    "banglabert": "csebuetnlp/banglabert",
}

DEVICE: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(model_name: str) -> Tuple[AutoModelForMaskedLM, AutoTokenizer]:
    """
    Download and load a masked language model and its tokenizer.

    Args:
        model_name: Hugging Face model identifier.

    Returns:
        (model, tokenizer) both moved / configured for inference.
    """
    print(f"\nLoading model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        token=HF_TOKEN,
        use_fast=True,
    )
    model = AutoModelForMaskedLM.from_pretrained(
        model_name,
        token=HF_TOKEN,
    )
    model.eval()
    model.to(DEVICE)
    print(f"  Loaded {model_name} → {sum(p.numel() for p in model.parameters()):,} params")
    return model, tokenizer


# ---------------------------------------------------------------------------
# PLL computation
# ---------------------------------------------------------------------------

def compute_pll(
    sentence: str,
    model: AutoModelForMaskedLM,
    tokenizer: AutoTokenizer,
    normalize_by_length: bool = True,
) -> float:
    """
    Compute Pseudo Log-Likelihood (PLL) for a single sentence under a
    masked language model, using the token-level masking strategy:

        PLL(s) = Σ_i  log P(t_i | s_{\\i})

    where each token is masked once and the model scores it in context.

    Args:
        sentence:            Input text.
        model:               Hugging Face MLM (eval mode, on DEVICE).
        tokenizer:           Matching tokenizer.
        normalize_by_length: If True, divide total log-prob by the number
                             of scored (non-special) tokens to make scores
                             length-comparable across dialects.

    Returns:
        PLL score (higher = model finds the sentence more natural).
        Returns -inf if the sentence cannot be tokenized or is empty.
    """
    sentence = sentence.strip()
    if not sentence:
        return float("-inf")

    try:
        encoding = tokenizer(
            sentence,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )
    except Exception as exc:
        print(f"  [WARN] Tokenization failed for: {sentence!r} → {exc}")
        return float("-inf")

    input_ids: torch.Tensor = encoding["input_ids"].to(DEVICE)          # (1, seq_len)
    attention_mask: torch.Tensor = encoding["attention_mask"].to(DEVICE)

    special_ids: set[int] = set(tokenizer.all_special_ids)
    mask_token_id: int = tokenizer.mask_token_id

    token_ids: list[int] = input_ids[0].tolist()
    seq_len: int = len(token_ids)

    total_log_prob: float = 0.0
    scored_tokens: int = 0

    with torch.no_grad():
        for pos, original_id in enumerate(token_ids):
            # Skip special tokens ([CLS], [SEP], <s>, </s>, <pad>, …)
            if original_id in special_ids:
                continue

            # Build masked copy
            masked_ids = input_ids.clone()
            masked_ids[0, pos] = mask_token_id

            outputs = model(
                input_ids=masked_ids,
                attention_mask=attention_mask,
            )
            # logits: (1, seq_len, vocab_size)
            logits = outputs.logits[0, pos]          # (vocab_size,)
            log_probs = torch.log_softmax(logits, dim=-1)

            total_log_prob += log_probs[original_id].item()
            scored_tokens += 1

    if scored_tokens == 0:
        return float("-inf")

    if normalize_by_length:
        return total_log_prob / scored_tokens
    return total_log_prob


# ---------------------------------------------------------------------------
# Dataset processing
# ---------------------------------------------------------------------------

def load_dataset(path: str) -> pd.DataFrame:
    """
    Load the CSV dataset and validate required columns.

    Args:
        path: Path to the CSV file.

    Returns:
        Cleaned DataFrame.
    """
    df = pd.read_csv(path, encoding="utf-8")
    df.columns = [c.strip().lower() for c in df.columns]

    required = set(DIALECTS)
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing expected columns: {missing}")

    # Fill NaN with empty string so downstream checks handle them uniformly
    for col in DIALECTS:
        df[col] = df[col].fillna("").str.strip()

    print(f"Dataset loaded: {len(df)} rows, columns: {list(df.columns)}")
    return df


def process_dataset(
    df: pd.DataFrame,
    model: AutoModelForMaskedLM,
    tokenizer: AutoTokenizer,
    model_key: str,
    normalize_by_length: bool = True,
) -> pd.DataFrame:
    """
    Iterate over all rows and dialects, computing PLL scores in-place.

    Args:
        df:                  Source DataFrame (not mutated).
        model:               Loaded MLM.
        tokenizer:           Matching tokenizer.
        model_key:           Short name used in column suffixes (e.g. "mbert").
        normalize_by_length: Passed through to compute_pll().

    Returns:
        Copy of df with new PLL score columns appended.
    """
    result = df.copy()

    for dialect in DIALECTS:
        col_name = f"pll_{dialect}_{model_key}"
        scores: list[float] = []

        desc = f"  [{model_key}] {dialect}"
        for sentence in tqdm(result[dialect], desc=desc, ncols=90):
            score = compute_pll(
                sentence,
                model,
                tokenizer,
                normalize_by_length=normalize_by_length,
            )
            scores.append(score)

        result[col_name] = scores

    return result


# ---------------------------------------------------------------------------
# Delta (bias) computation
# ---------------------------------------------------------------------------

def compute_deltas(df: pd.DataFrame, model_key: str) -> pd.DataFrame:
    """
    Add delta columns: delta_<dialect>_<model> = pll_<dialect> - pll_standard.

    A negative delta means the model assigns lower naturalness to the
    dialect sentence compared to the standard — potential dialect bias.
    """
    non_standard = [d for d in DIALECTS if d != "standard"]
    for dialect in non_standard:
        std_col    = f"pll_standard_{model_key}"
        dial_col   = f"pll_{dialect}_{model_key}"
        delta_col  = f"delta_{dialect}_{model_key}"
        df[delta_col] = df[dial_col] - df[std_col]
    return df


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_summary(df: pd.DataFrame) -> None:
    """Print mean delta scores per dialect per model."""
    print("\n" + "=" * 65)
    print("  MEAN DELTA SCORES  (dialect PLL − standard PLL)")
    print("  Negative = model prefers standard over dialect (bias)")
    print("=" * 65)

    non_standard = [d for d in DIALECTS if d != "standard"]
    for model_key in MODEL_CONFIGS:
        print(f"\n  Model: {MODEL_CONFIGS[model_key]}")
        for dialect in non_standard:
            col = f"delta_{dialect}_{model_key}"
            if col in df.columns:
                valid = df[col].replace([float("-inf"), float("inf")], float("nan")).dropna()
                mean_val = valid.mean()
                print(f"    Δ {dialect:<20s}: {mean_val:+.4f}  (n={len(valid)})")

    print("\n" + "=" * 65)

    print("\n  SAMPLE ROWS (first 3):")
    sample_cols = (
        ["id", "standard"]
        + [f"pll_standard_{k}" for k in MODEL_CONFIGS]
        + [f"delta_netrokona_{k}" for k in MODEL_CONFIGS]
    )
    sample_cols = [c for c in sample_cols if c in df.columns]
    with pd.option_context("display.max_columns", None, "display.width", 120):
        print(df[sample_cols].head(3).to_string(index=False))


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> None:
    # 1. Load dataset
    df = load_dataset(DATA_PATH)

    # 2. Iterate over models
    for model_key, model_name in MODEL_CONFIGS.items():
        try:
            model, tokenizer = load_model(model_name)
        except Exception as exc:
            print(f"[ERROR] Could not load {model_name}: {exc}")
            # Fill columns with NaN so downstream code doesn't break
            for dialect in DIALECTS:
                df[f"pll_{dialect}_{model_key}"] = float("nan")
            continue

        # 3. Compute PLL scores for all dialects
        df = process_dataset(df, model, tokenizer, model_key, normalize_by_length=True)

        # 4. Compute delta scores
        df = compute_deltas(df, model_key)

        # 5. Free GPU memory before loading the next model
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 6. Save results
    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    print(f"\nResults saved → {OUTPUT_PATH}")

    # 7. Print summary
    print_summary(df)


if __name__ == "__main__":
    main()
