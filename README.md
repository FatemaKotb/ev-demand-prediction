# EV charging demand prediction

**Question:** when a car plugs in, can we predict how much energy (kWh) the session will use?

Built with PySpark for CMP735 Data Analytics and Business Intelligence, Cairo University.

## Setup

1. Install Python 3.10 or newer and Java 17 or 21. The full run needs about 6 GB of free memory.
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
| `03_build_features` | `src/features.py` | Time and history inputs, split by time |
| `04_train_models` | `src/train.py` | Tunes and trains every model |
| `05_evaluate_compare` | `src/evaluate.py` | Scores and figures that compare the models |

## Method

- **Inputs:** only what is known at plug-in. The current session's end time, duration and energy are never used, and earlier sessions count only if they had already ended.
- **Split:** by time. The oldest 70% of sessions train, the next 15% validate, the newest 15% test.
- **Models:** Linear Regression, Regression Tree, Random Forest, Gradient Boosting, XGBoost, and stacking, which combines the other five.
- **Baselines:** the mean energy, and the user's own past average.
- **Choice of model:** by validation error only. Each finished model predicts the test set once, and those scores never influence a choice. Stacking gets its validation score from five folds of the validation set.
- **Final models:** with the best parameters chosen, the model and its preprocessing are fitted again on training + validation, then predict the test set.

## Experiments

| Experiment | Inputs |
|---|---|
| A | Basic: time, location and charger |
| B | Basic + past charging history |

Comparing A and B shows how much a user's past charging improves the predictions. A bootstrap over the test users gives a 95% interval for the difference (Figure 9). If the interval includes 0, the difference could be chance.

## Limitations

- **Identified users only:** 31,553 of the 72,856 sessions (43%) share user ID 0, which covers non-members and members of other companies. They have no individual history, so they are left out, and the results do not apply to them.
- **One operator, one country, one year:** other places and years may differ.
- **One time split:** the test set covers only 18 August to 30 September 2022, so the results may differ in other months.

## Results

Every run size has its own folder: `results/full` for the full dataset, and for example `results/test_50_rows` for a test run. Each folder holds:

- `report.txt`: the best model and all tables in one readable file.
- `tables`: each table as a CSV, including the numbers behind the figures under the same names. `test_predictions.csv` has the prediction of every model for every test session.
- `figures`: 14 numbered figures. 1–7 describe the data, 8–11 the models, and 12–14 the errors.
- `run_log.txt`: the progress of the training.

Each model is saved as soon as it finishes, in `results/models`, with its predictions. If a run stops halfway, running it again skips the finished models. They are only reused when the rows, the inputs and the model settings are the same. Deleting `results/checkpoints` trains everything again.

## Run on Kaggle

`notebooks/kaggle_run.ipynb` clones this repo, runs every stage in its own cell and saves the results as one zip. Its first cell lists what it needs. XGBoost trains on the GPU when there is one, and Spark's own models use the CPU.

## Run on a cluster

### On one computer, with Docker

`compose.yaml` starts a small cluster: a master and two workers, each in its own container. It needs [Docker](https://docs.docker.com/get-started/get-docker/) and the dataset in `data/raw`, but no Python or Java.

```
docker compose up -d --build            # start the cluster, slow the first time
docker compose run --rm driver          # quick check with MAX_ROWS rows
docker compose run --rm driver --full   # the full dataset
docker compose down                     # stop the cluster
```

The workers are listed at http://localhost:8080 while the cluster runs. The results are saved in `results`, as in a normal run. The cluster can use up to about 8 GB of memory.

### On several machines

Every machine needs Python with `requirements.txt` installed. Put the `raw` folder on storage that all of them can read, then:

```
export EV_DATA_DIR=hdfs:///path/to/ev-demand
spark-submit --master spark://MASTER:7077 --driver-memory 4g --executor-memory 4g main.py --full
```

## Credits

Dataset and the R scripts in `reference/authors_r_code`: Baek, K., Lee, E. & Kim, J. *A dataset for multi-faceted analysis of electric vehicle charging transactions.* Scientific Data 11, 262 (2024). https://doi.org/10.1038/s41597-024-02942-9 (CC BY 4.0)
