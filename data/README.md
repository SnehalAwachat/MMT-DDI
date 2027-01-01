# Data

## Sample file
`mmt_ddi_synthetic_sample.csv` is provided only to illustrate the expected file format and support pipeline testing.

## Real experimental data
The paper experiments use DrugBank:
https://go.drugbank.com

Raw DrugBank files are not stored in this repository due to license restrictions.

### Expected CSV columns
```text
drug1_id,drug2_id,drug1_name,drug2_name,drug1_smiles,drug2_smiles,drug1_description,drug2_description,enzymes,targets,transporters,pathways,label
```

### How to prepare data
1. Create a DrugBank account and download the required release (e.g., DrugBank 5.1.x).
2. Extract SMILES, drug descriptions, biological annotations, and interaction records.
3. Run:

```bash
python src/preprocess.py --input_csv /path/to/your_pairs.csv --output_csv data/processed/ddi_pairs.csv
```

4. Place processed files in `data/processed/`.
