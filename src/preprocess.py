"""
Preprocess a user-provided DDI CSV into the format expected by MMT-DDI.

Input CSV should already contain pair-level rows with SMILES, text, biology, and labels.
This script mainly cleans text, fills missing values, and optionally filters rows.
"""

import argparse
import os

import pandas as pd


REQUIRED_COLUMNS = [
    "drug1_id",
    "drug2_id",
    "drug1_smiles",
    "drug2_smiles",
    "drug1_description",
    "drug2_description",
    "enzymes",
    "targets",
    "transporters",
    "pathways",
    "label",
]


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = " ".join(text.split())
    return text.strip()


def main(input_csv: str, output_csv: str):
    df = pd.read_csv(input_csv)

    # create missing optional columns if needed
    for col in REQUIRED_COLUMNS:
        if col not in df.columns:
            if col in ["enzymes", "targets", "transporters", "pathways", "drug1_description", "drug2_description"]:
                df[col] = ""
            else:
                raise ValueError(f"Missing required column: {col}")

    df["drug1_description"] = df["drug1_description"].apply(clean_text)
    df["drug2_description"] = df["drug2_description"].apply(clean_text)
    df["drug1_smiles"] = df["drug1_smiles"].fillna("").astype(str)
    df["drug2_smiles"] = df["drug2_smiles"].fillna("").astype(str)

    # drop pairs with empty SMILES on both sides
    before = len(df)
    df = df[(df["drug1_smiles"].str.len() > 0) & (df["drug2_smiles"].str.len() > 0)].copy()
    after = len(df)
    print(f"Removed {before - after} rows with missing SMILES. Remaining: {after}")

    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"Wrote cleaned CSV to: {output_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv", type=str, required=True)
    parser.add_argument("--output_csv", type=str, default="data/processed/ddi_pairs.csv")
    args = parser.parse_args()
    main(args.input_csv, args.output_csv)
