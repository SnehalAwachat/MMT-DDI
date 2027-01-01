## Data
This project uses the **DrugBank** database:  
https://go.drugbank.com

Because of DrugBank license restrictions, raw data files are **not** included in this repository.

### Synthetic sample
This repository includes a synthetic sample for pipeline testing only:

`data/mmt_ddi_synthetic_sample.csv`

This file is **not** DrugBank data and must not be used as a biomedical benchmark.

### How to prepare data
1. Create a DrugBank account and download the required release (e.g., DrugBank 5.1.x).
2. Extract SMILES, drug descriptions, biological annotations (enzymes, targets, transporters, pathways), and interaction records.
3. Run the preprocessing script:

```bash
python src/preprocess.py --drugbank_dir /path/to/drugbank --output_dir data/processed
