#!/usr/bin/env python3
"""
Step 1 of 2: Run SANDS to filter the survey responses.

Saves two CSVs and EXITS so the BERT model is fully unloaded before
you start the LLM coding step (important on 8GB-RAM machines).

Install:
    pip install pandas openpyxl torch transformers tqdm

Run:
    python step1_sands_filter.py \
        --xlsx VOTAVI_qualitative_v0.1.xlsx \
        --kept-out  sands_kept.csv \
        --excluded-out sands_excluded.csv
"""

import argparse
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification


SANDS_CATEGORIES = ["Gibberish", "Uncertainty", "Refusal", "High-risk", "Valid"]
KEEP_CATEGORIES  = {"Valid", "High-risk"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--xlsx", required=True)
    p.add_argument("--kept-out",     default="sands_kept.csv")
    p.add_argument("--excluded-out", default="sands_excluded.csv")
    p.add_argument("--batch-size",   type=int, default=16)   # smaller for 8GB
    args = p.parse_args()

    df = pd.read_excel(args.xlsx, sheet_name="All_data")
    df = df.dropna(subset=["Q123_en"]).copy()
    df["Q123_en"] = df["Q123_en"].astype(str).str.strip()
    df = df[df["Q123_en"] != ""].copy()
    print(f"Non-empty responses: {len(df)}")

    tok   = AutoTokenizer.from_pretrained("NCHS/SANDS")
    model = AutoModelForSequenceClassification.from_pretrained("NCHS/SANDS")
    model.eval()

    texts, all_scores = df["Q123_en"].tolist(), []
    for i in tqdm(range(0, len(texts), args.batch_size), desc="SANDS"):
        batch = texts[i:i+args.batch_size]
        with torch.no_grad():
            t = tok(batch, padding=True, truncation=True, return_tensors="pt")
            probs = torch.softmax(model(**t).logits, dim=1).cpu().numpy()
            all_scores.extend(probs)

    df["sands_category"] = [SANDS_CATEGORIES[s.argmax()] for s in all_scores]
    for idx, cat in enumerate(SANDS_CATEGORIES):
        col = f"sands_{cat.lower().replace('-', '_')}_score"
        df[col] = [float(s[idx]) for s in all_scores]

    kept     = df[ df["sands_category"].isin(KEEP_CATEGORIES)]
    excluded = df[~df["sands_category"].isin(KEEP_CATEGORIES)]

    kept.to_csv(args.kept_out, index=False)
    excluded.to_csv(args.excluded_out, index=False)

    print("\nSANDS distribution:")
    print(df["sands_category"].value_counts())
    print(f"\nKept     -> {args.kept_out}  ({len(kept)} rows)")
    print(f"Excluded -> {args.excluded_out}  ({len(excluded)} rows)")
    print("\nNow run step2_ollama_coding.py")


if __name__ == "__main__":
    main()
