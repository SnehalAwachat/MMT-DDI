## Data
This project uses the DrugBank database:  
https://go.drugbank.com

Raw DrugBank files are not included in this repository due to license restrictions.

### Sample file
`data/mmt_ddi_synthetic_sample.csv` is provided only to illustrate the expected file format and support pipeline testing.

### How to prepare data
1. Create a DrugBank account and download the required release (e.g., DrugBank 5.1.x).
2. Extract SMILES, drug descriptions, biological annotations, and interaction records.
3. Run the preprocessing script:

```bash
python src/preprocess.py --drugbank_dir /path/to/drugbank --output_dir data/processed
