# MovieLens near-cold-start benchmark

Compare popularity, collaborative filtering (CF), LLM ranking and their hybrid as users reveal 3, 5, 10 or 20 ratings. See the [protocol](docs/experimental_protocol.md), [interfaces](docs/interfaces.md) and [config](configs/experiment.json).

## Setup

From the repository root, create a Python environment and install dependencies. In PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On macOS or Linux, use `python3 -m venv .venv` and `.venv/bin/python -m pip install -r requirements.txt`.

Download [MovieLens 10M](https://grouplens.org/datasets/movielens/10m/) and place `ratings.dat` and `movies.dat` under `data/raw/`. Keep raw data and credentials local. Start with the validation pilot once the runner and rankers are implemented.

## Ownership

| Owner | Files |
| --- | --- |
| Andrew · Data and evaluation | `notebooks/01_dataset_analysis.ipynb`, `src/preprocessing.py`, `src/dataset.py`, `src/evaluation.py`, `src/models/popularity.py`, `src/models/random_ranker.py`, `data/processed/` |
| Jess · CF | `src/models/collaborative.py`, `notebooks/02_cf_analysis.ipynb` |
| Hayden · LLM and integration | `src/models/llm_ranker.py`, optional `src/models/embeddings.py`, `src/experiments.py`, `notebooks/03_llm_analysis.ipynb`, `configs/`, `docs/`, `README.md`, `.gitignore` |
| Jess and Hayden | `src/models/hybrid.py` |
| Everyone | `requirements.txt`, `tests/`, `results/` |

Work on `data-evaluation`, `collaborative-filtering`, or `llm-recommendation` and open pull requests into `main`.
