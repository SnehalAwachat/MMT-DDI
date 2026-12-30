# MMT-DDI

Multimodal Transformer with Cross-Attention for Multi-Type Drug-Drug Interaction Prediction.

## Overview
MMT-DDI integrates three complementary drug modalities:
- Molecular structure (SMILES) via a Graph Neural Network
- Free-text drug descriptions via BioBERT
- Biological annotations (enzymes, targets, transporters, pathways) via an MLP

These representations are fused using a cross-attention mechanism for multi-type DDI prediction.

## Data
This project uses the **DrugBank** database:  
https://go.drugbank.com

Because of DrugBank license restrictions, raw data files are **not** included in this repository.

### How to prepare data
1. Create a DrugBank account and download the required release (e.g., DrugBank 5.1.x).
2. Extract SMILES, drug descriptions, biological annotations (enzymes, targets, transporters, pathways), and interaction records.
3. Run the preprocessing script:

```bash
python src/preprocess.py --drugbank_dir /path/to/drugbank --output_dir data/processed
