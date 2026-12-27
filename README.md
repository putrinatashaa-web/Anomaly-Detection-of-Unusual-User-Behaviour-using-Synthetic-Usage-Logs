# Anomaly detection in agentic AI usage logs: dataset and data preparation

Code and data for a data science thesis project.

**All data are synthetic.** They do not represent real users, organisations or platform activity.

## Folders
| Folder | Content |
|---|---|
| `generator/` | Scripts that generate and validate the dataset (seed 2026) |
| `preparation/` | Data understanding and data preparation (no model training) |
| `data/` | Generated CSV files with 1%, 2%, 5% and 10% anomaly session rates |
| `figures/` | Charts from the preparation script |

## How to run
Install the libraries:

    pip install -r requirements.txt

Generate the dataset again (writes to `generator/out/`):

    cd generator
    python generate_synthetic_logs.py out

Prepare the data (writes to `data/prepared/`):

    cd data
    python ../preparation/thesis_data_preparation.py

## Important rules
* Label columns (`is_anomaly`, `anomaly_type`, `severity` and similar) are for evaluation only and must not be model inputs.
* `users.csv` holds hidden generator settings. These are not observable features.
* Train on the `train` split (no anomalies), tune on `validation`, report on `test`.
