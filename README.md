# EV charging demand prediction

**Question:** when a car plugs in, can we predict how much energy (kWh) the session will use?

Built with PySpark for CMP735 Data Analytics and Business Intelligence, Cairo University.

## Setup

1. Install Python 3.10 or newer and Java 17 or 21.
2. Run `pip install -r requirements.txt`.
3. Download the [dataset](https://doi.org/10.6084/m9.figshare.22495141.v1) and save it as `data/raw/ChargingRecords.csv`.

On Windows, Spark needs extra Hadoop files to save data. WSL or Google Colab avoids that.

## Run

Run the notebooks in order, 01 to 05, or run everything at once:

```
python main.py                    # quick check with MAX_ROWS rows
python main.py --max-rows 20000   # any other size
python main.py --full             # the full dataset
```

The notebooks take the number of rows from `MAX_ROWS` in `src/config.py`. The final results need the full dataset (`MAX_ROWS = None`). Smaller runs only check that the code works, so they also try fewer parameters and smaller models.

## Stages

| Notebook | Script | What it does |
|---|---|---|
| `01_prepare_data` | `src/prepare.py` | Loads and cleans the sessions, removes user ID 0, limits the rows |
| `02_explore_data` | `src/explore.py` | Summary statistics and figures |
| `03_build_features` | `src/features.py` | Time and history inputs, split by time, K-means user groups |
| `04_train_models` | `src/train.py` | Tunes and trains every model |
| `05_evaluate_compare` | `src/evaluate.py` | Scores, figures and the literature comparison |

## Method

- **Inputs:** only what is known at plug-in. The current session's end time, duration and energy are never used, and earlier sessions count only if they had already ended.
- **Split:** by time. The oldest 70% of sessions train, the next 15% validate, the newest 15% test.
- **Models:** Linear Regression, Regression Tree, Random Forest, Gradient Boosting, XGBoost, and stacking, which combines the other five.
- **Baselines:** the mean energy, and the user's own past average.
- **Choice of model:** by validation error only. The test set is predicted once, at the end.

| Experiment | Inputs |
|---|---|
| A | Basic: time, location and charger |
| B | Basic + user group |
| C | Basic + past charging history |
| D | Basic + user group + history |

## Results

All results are saved as text files, together with the figures:

- `results/report.txt`: all tables of the last run in one readable file.
- `results/tables`: each table as a CSV, including the numbers behind every figure under the same name.
- `results/metrics.csv`: the scores of every run so far.
- `results/figures`: 17 numbered figures. 1–7 describe the data, 8–9 the user groups, 10–13 the models, 14–16 the errors, and 17 the comparison with published papers.
- `results/run_log.txt`: the progress of every run.
- `results/literature.csv`: the published results used for comparison.

Each model is saved as soon as it finishes, in `results/models`, with its predictions. If a run stops halfway, running it again skips the finished models. They are only reused when the rows, the data and the model settings are the same. Deleting `results/checkpoints` trains everything again.

## Run on Kaggle

`notebooks/kaggle_run.ipynb` clones this repo, runs every stage in its own cell and saves the results as one zip. Its first cell lists what it needs. XGBoost trains on the GPU when there is one, and Spark's own models use the CPU.

## Run on a cluster

Every machine needs Python with `requirements.txt` installed. Put the `raw` folder on storage that all of them can read, then:

```
export EV_DATA_DIR=hdfs:///path/to/ev-demand
spark-submit --master spark://MASTER:7077 main.py --full
```

## Credits

Dataset and the R scripts in `reference/authors_r_code`: Baek, K., Lee, E. & Kim, J. *A dataset for multi-faceted analysis of electric vehicle charging transactions.* Scientific Data 11, 262 (2024). https://doi.org/10.1038/s41597-024-02942-9 (CC BY 4.0)
