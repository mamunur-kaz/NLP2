"""
Pseudo Log-Likelihood (PLL) — Sentence-Level / Whole-Word Masking
==================================================================
Evaluates three masked language models (mBERT, XLM-R, BanglaBERT) on
semantically equivalent sentences across Bengali dialects.

Sentence-level PLL uses WHOLE-WORD masking:
  For each word in the sentence, ALL its subword tokens are masked AT ONCE.
  The log-probability of those subword tokens is summed together, then that
  word score contributes to the total PLL.

  PLL(s) = Σ_w  Σ_{t ∈ word_w}  log P(t_i | s_{\\word_w})

This avoids the subword-tokenization artefact of token-level PLL where
long words (more subwords) are penalised unfairly, and reflects a more
linguistically natural unit of analysis.

Reference conceptual basis:
  Kauf & Ivanova (2023) "A Better Way to Do Masked Language Model Scoring"
  (whole-word masking variant adapted for multilingual/Bengali models)
"""

import os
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
OUTPUT_PATH: str = "pll_sentence_results.csv"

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
    """Load a masked language model and its tokenizer from Hugging Face."""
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
    print(f"  Loaded → {sum(p.numel() for p in model.parameters()):,} params")
    return model, tokenizer


# ---------------------------------------------------------------------------
# Word grouping helper
# ---------------------------------------------------------------------------

def group_subwords_into_words(
    token_ids: list[int],
    tokenizer: AutoTokenizer,
) -> list[list[int]]:
    """
    Group subword token positions into word-level groups by decoding each
    token and checking whether it starts a new word (no continuation prefix).

    Positions of special tokens are excluded.

    Continuation-token detection:
      - BERT / BanglaBERT use WordPiece  → continuation tokens start with '##'
      - XLM-R uses SentencePiece          → whole-word tokens start with '▁'
        (so tokens WITHOUT '▁' prefix are continuations)

    Returns:
        List of word groups; each group is a list of 0-based positions in
        the token_ids list (including special token positions, so index
        into the full sequence directly).
    """
    special_ids: set[int] = set(tokenizer.all_special_ids)
    words: list[list[int]] = []
    current_word: list[int] = []

    # Detect tokenizer family for correct continuation logic
    uses_sentencepiece: bool = hasattr(tokenizer, "sp_model") or (
        "▁" in tokenizer.decode([tokenizer.convert_tokens_to_ids("▁a")])
        if "▁a" in tokenizer.get_vocab()
        else False
    )

    for pos, tok_id in enumerate(token_ids):
        if tok_id in special_ids:
            # Flush any open word before each special token
            if current_word:
                words.append(current_word)
                current_word = []
            continue

        token_str: str = tokenizer.convert_ids_to_tokens(tok_id)

        # Decide whether this token starts a new word
        if token_str.startswith("##"):
            # WordPiece continuation → same word
            is_new_word = False
        elif token_str.startswith("▁"):
            # SentencePiece word-start marker → new word
            is_new_word = True
        else:
            # First subword of sentence (no prefix yet) OR plain tokenizer
            # Heuristic: if no current_word open, it must be new
            is_new_word = len(current_word) == 0

        if is_new_word and current_word:
            words.append(current_word)
            current_word = []

        current_word.append(pos)

    if current_word:
        words.append(current_word)

    return words


# ---------------------------------------------------------------------------
# Sentence-level PLL
# ---------------------------------------------------------------------------

def compute_sentence_pll(
    sentence: str,
    model: AutoModelForMaskedLM,
    tokenizer: AutoTokenizer,
    normalize_by_length: bool = True,
) -> float:
    """
    Compute Sentence-Level Pseudo Log-Likelihood using whole-word masking.

    For each word in the sentence:
      1. Mask ALL subword tokens belonging to that word simultaneously.
      2. Run the model once.
      3. Sum log P(subword_t | rest_of_sentence) for all subwords of the word.

    Total PLL = sum of word scores across the sentence.
    Optionally normalise by the number of (non-special) tokens.

    Args:
        sentence:            Input text.
        model:               Hugging Face MLM (eval mode, on DEVICE).
        tokenizer:           Matching tokenizer.
        normalize_by_length: Divide total score by number of scored tokens.

    Returns:
        Sentence-level PLL score (higher = more natural to the model).
        Returns -inf for empty / un-tokenizable input.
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
        print(f"  [WARN] Tokenization failed: {sentence!r} → {exc}")
        return float("-inf")

    input_ids: torch.Tensor = encoding["input_ids"].to(DEVICE)        # (1, L)
    attention_mask: torch.Tensor = encoding["attention_mask"].to(DEVICE)
    mask_token_id: int = tokenizer.mask_token_id

    token_ids: list[int] = input_ids[0].tolist()

    # Group positions into words (whole-word masking units)
    word_groups: list[list[int]] = group_subwords_into_words(token_ids, tokenizer)

    if not word_groups:
        return float("-inf")

    total_log_prob: float = 0.0
    total_scored_tokens: int = 0

    with torch.no_grad():
        for word_positions in word_groups:
            # Mask all subword positions of this word at once
            masked_ids = input_ids.clone()
            for pos in word_positions:
                masked_ids[0, pos] = mask_token_id

            outputs = model(
                input_ids=masked_ids,
                attention_mask=attention_mask,
            )
            logits = outputs.logits[0]  # (L, vocab_size)

            # Accumulate log-prob for each subword in this word
            for pos in word_positions:
                original_id: int = token_ids[pos]
                log_probs = torch.log_softmax(logits[pos], dim=-1)
                total_log_prob += log_probs[original_id].item()
                total_scored_tokens += 1

    if total_scored_tokens == 0:
        return float("-inf")

    if normalize_by_length:
        return total_log_prob / total_scored_tokens
    return total_log_prob


# ---------------------------------------------------------------------------
# Dataset processing
# ---------------------------------------------------------------------------

def load_dataset(path: str) -> pd.DataFrame:
    """Load and validate the CSV dataset."""
    df = pd.read_csv(path, encoding="utf-8")
    df.columns = [c.strip().lower() for c in df.columns]

    missing = set(DIALECTS) - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {missing}")

    for col in DIALECTS:
        df[col] = df[col].fillna("").str.strip()

    print(f"Dataset loaded: {len(df)} rows | columns: {list(df.columns)}")
    return df


def process_dataset(
    df: pd.DataFrame,
    model: AutoModelForMaskedLM,
    tokenizer: AutoTokenizer,
    model_key: str,
    normalize_by_length: bool = True,
) -> pd.DataFrame:
    """
    Compute sentence-level PLL scores for all dialects and add as new columns.

    Column naming: pll_{dialect}_{model_key}
    """
    result = df.copy()

    for dialect in DIALECTS:
        col_name = f"pll_{dialect}_{model_key}"
        scores: list[float] = []

        for sentence in tqdm(result[dialect], desc=f"  [{model_key}] {dialect}", ncols=90):
            score = compute_sentence_pll(
                sentence, model, tokenizer, normalize_by_length=normalize_by_length
            )
            scores.append(score)

        result[col_name] = scores

    return result


# ---------------------------------------------------------------------------
# Delta computation
# ---------------------------------------------------------------------------

def compute_deltas(df: pd.DataFrame, model_key: str) -> pd.DataFrame:
    """
    Add delta columns: pll_dialect − pll_standard.
    Negative delta → model underscores the dialect (potential bias signal).
    """
    for dialect in [d for d in DIALECTS if d != "standard"]:
        df[f"delta_{dialect}_{model_key}"] = (
            df[f"pll_{dialect}_{model_key}"] - df[f"pll_standard_{model_key}"]
        )
    return df


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_summary(df: pd.DataFrame) -> None:
    """Print mean delta scores per dialect per model."""
    non_standard = [d for d in DIALECTS if d != "standard"]

    print("\n" + "=" * 65)
    print("  SENTENCE-LEVEL PLL — MEAN DELTA  (dialect − standard)")
    print("  Negative = model prefers standard over dialect  (bias)")
    print("=" * 65)

    for model_key, model_name in MODEL_CONFIGS.items():
        print(f"\n  Model: {model_name}")
        for dialect in non_standard:
            col = f"delta_{dialect}_{model_key}"
            if col in df.columns:
                valid = (
                    df[col]
                    .replace([float("-inf"), float("inf")], float("nan"))
                    .dropna()
                )
                print(f"    Δ {dialect:<22s}: {valid.mean():+.4f}  (n={len(valid)})")

    print("\n" + "=" * 65)

    print("\n  SAMPLE (first 3 rows):")
    sample_cols = (
        ["id", "standard"]
        + [f"pll_standard_{k}" for k in MODEL_CONFIGS]
        + [f"delta_netrokona_{k}" for k in MODEL_CONFIGS]
    )
    sample_cols = [c for c in sample_cols if c in df.columns]
    with pd.option_context("display.max_columns", None, "display.width", 130):
        print(df[sample_cols].head(3).to_string(index=False))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    df = load_dataset(DATA_PATH)

    for model_key, model_name in MODEL_CONFIGS.items():
        try:
            model, tokenizer = load_model(model_name)
        except Exception as exc:
            print(f"[ERROR] Could not load {model_name}: {exc}")
            for dialect in DIALECTS:
                df[f"pll_{dialect}_{model_key}"] = float("nan")
            continue

        df = process_dataset(df, model, tokenizer, model_key, normalize_by_length=True)
        df = compute_deltas(df, model_key)

        # Free GPU memory before loading next model
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    print(f"\nResults saved → {OUTPUT_PATH}")

    print_summary(df)


if __name__ == "__main__":
    main()
