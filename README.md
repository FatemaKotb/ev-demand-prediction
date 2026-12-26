# Electric Vehicle Charging Demand Prediction with PySpark

A PySpark pipeline that predicts how much energy (kWh) an electric vehicle charging session will use at the moment the car plugs in. Five regression models and a stacking ensemble are compared with two simple baselines on 41,270 real charging sessions from South Korea. Each model is trained twice, with and without the user's charging history, to measure how much past behaviour improves the predictions.

Course project for CMP735 Data Analytics and Business Intelligence, Cairo University.

## Structure

```
main.py                    runs every stage in order
main.ipynb                 the same, with the tables and figures shown on the way
src/
  prepare.py               1. load and clean the sessions
  explore.py               2. summary statistics and figures
  features.py              3. time and history inputs, split by time
  train.py                 4. tune and train every model
  evaluate.py              5. scores and figures on the test set
  config.py                settings, such as the number of rows
reference/authors_r_code/  R scripts of the dataset's authors
compose.yaml, Dockerfile   a small Spark cluster in Docker
```

## Running it

Needs Python 3.10 or newer, Java 17 or 21, and about 6 GB of free memory for the full run.

1. Install the dependencies: `pip install -r requirements.txt`
2. Download the [dataset](https://doi.org/10.6084/m9.figshare.22495141.v1) and save it as `data/raw/ChargingRecords.csv`.
3. Run `main.py`, or open `main.ipynb` and run its cells in order:

```bash
python main.py          # quick check with 50 rows
python main.py --full   # the full dataset
```

In the notebook, set `MAX_ROWS = None` under "Settings" for the full dataset. Small runs only check that the code works.

`main.ipynb` also runs on Kaggle, where it gets the code by itself and can use a GPU. Its first cell lists what it needs there.

Results are saved in `results/full` or `results/test_50_rows`: a report, the tables, 14 figures and the run log. If a run stops halfway, running it again skips the finished models.

On Windows, use Docker, WSL or Kaggle, because Spark needs extra Hadoop files there.

Seed 42 throughout.

## Method

- **Inputs:** only what is known at plug-in. Experiment A uses time, location and charger. Experiment B adds the user's past sessions that had already ended.
- **Split:** by time, with the oldest 70% of sessions for training, the next 15% for validation and the newest 15% for testing.
- **Model choice:** by validation error only. The chosen settings are then fitted again on training + validation.
- **Effect of history:** a bootstrap over the test users gives a 95% interval for the difference between A and B.

## Results

Test-set performance on the full dataset (errors in kWh):

| Model | RMSE (A) | RMSE (B) | MAE (B) | R² (B) |
|---|---|---|---|---|
| Linear Regression | | | | |
| Regression Tree | | | | |
| Random Forest | | | | |
| Gradient Boosting | | | | |
| XGBoost | | | | |
| Stacking | | | | |

| Baseline | RMSE | MAE | R² |
|---|---|---|---|
| Mean energy | | | |
| User's past average | | | |

## Limitations

- **Identified users only:** 31,553 of the 72,856 sessions (43%) share user ID 0, which covers non-members and members of other companies. They have no individual history, so they are left out, and the results do not apply to them.
- **One operator, one country, one year:** other places and years may differ.
- **One time split:** the test set covers only 18 August to 30 September 2022, so the results may differ in other months.

## Running on a Spark cluster

With [Docker](https://docs.docker.com/get-started/get-docker/), a master and two workers run on one computer. No Python or Java is needed, but the cluster can use up to about 8 GB of memory.

```bash
docker compose up -d --build            # start the cluster, listed at http://localhost:8080
docker compose run --rm driver          # quick check, add --full for the full dataset
docker compose down                     # stop the cluster
```

On several machines, install the dependencies on each one and put the `raw` folder on storage that all of them can read:

```bash
export EV_DATA_DIR=hdfs:///path/to/ev-demand
spark-submit --master spark://MASTER:7077 --driver-memory 4g --executor-memory 4g main.py --full
```

## Credits

Dataset and R scripts: Baek, K., Lee, E. & Kim, J. *A dataset for multi-faceted analysis of electric vehicle charging transactions.* Scientific Data 11, 262 (2024). https://doi.org/10.1038/s41597-024-02942-9 (CC BY 4.0)

Code licensed under MIT.

## Contributors

| [<img src="https://github.com/FatemaKotb.png" width="80" alt="Fatema Kotb"/><br/>Fatema Kotb](https://github.com/FatemaKotb) | [<img src="https://github.com/chiz8622.png" width="80" alt="Chahd ElZalaki"/><br/>Chahd ElZalaki](https://github.com/chiz8622) |
|:-:|:-:|
