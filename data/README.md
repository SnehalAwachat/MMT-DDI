# MMT-DDI

Multimodal Transformer with Cross-Attention for Multi-Type Drug-Drug Interaction Prediction.

## Overview
MMT-DDI integrates three complementary drug modalities:
- Molecular structure (SMILES) via a structural / graph-based encoder
- Free-text drug descriptions via a biomedical language model
- Biological annotations (enzymes, targets, transporters, pathways) via an MLP

These representations are fused using a cross-attention mechanism for multi-type DDI prediction.

## Repository structure
```text
MMT-DDI/
├── configs/default.yaml
├── data/
│   ├── README.md
│   └── mmt_ddi_synthetic_sample.csv
├── scripts/evaluate.py
├── src/
│   ├── dataset.py
│   ├── model.py
│   ├── preprocess.py
│   ├── train.py
│   └── utils.py
├── requirements.txt
└── README.md
```

## Data
This project uses the DrugBank database:
https://go.drugbank.com

Raw DrugBank files are not included in this repository due to license restrictions.

### Sample file
`data/mmt_ddi_synthetic_sample.csv` is provided only to illustrate the expected file format and support pipeline testing.

### How to prepare data
1. Create a DrugBank account and download the required release (e.g., DrugBank 5.1.x).
2. Extract SMILES, drug descriptions, biological annotations, and interaction records into a pair-level CSV.
3. Run the preprocessing script:

```bash
python src/preprocess.py --input_csv /path/to/your_pairs.csv --output_csv data/processed/ddi_pairs.csv
```

4. Update `configs/default.yaml` so that `data.csv_path` points to your processed CSV.

## Requirements
- Python 3.9+
- PyTorch
- Transformers
- scikit-learn, numpy, pandas, pyyaml, tqdm

```bash
pip install -r requirements.txt
```

## Training
From the repository root:

```bash
python src/train.py --config configs/default.yaml
```

The best checkpoint is saved to:

```text
checkpoints/best_model.pt
```

## Evaluation
```bash
python scripts/evaluate.py --config configs/default.yaml --checkpoint checkpoints/best_model.pt
```

## Notes
- The default config uses a lightweight text encoder for quick testing.
- For the full experimental setting described in the paper, use BioBERT (`dmis-lab/biobert-base-cased-v1.1`) and a full GAT-based molecular graph encoder.
- The synthetic sample is intended for pipeline testing only.

## Citation
If you use this code, please cite:

MMT-DDI: A Multimodal Transformer Framework for Multi-Type Drug-Drug Interaction Prediction.

## License
MIT License
