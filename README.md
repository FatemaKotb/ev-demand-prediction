# Electric Vehicle Charging Demand Prediction with PySpark

A PySpark pipeline that predicts how much energy (kWh) an electric vehicle charging session will use at the moment the car plugs in. Five regression models and a stacking ensemble are compared with two simple baselines on 41,270 real charging sessions from South Korea. Each model is trained twice, with and without the user's charging history, to measure how much past behaviour improves the predictions.

Course project for CMP735 Data Analytics and Business Intelligence, Cairo University.

## Structure

```
main.ipynb                 start here: runs every stage and shows the tables and figures
main.py                    the same stages as a script, used by the Spark cluster
src/
  prepare.py               1. load and clean the sessions
  explore.py               2. summary statistics and figures
  features.py              3. time and history inputs, split by time
  train.py                 4. tune and train every model
  evaluate.py              5. scores and figures on the test set
  config.py                settings, such as the split and the random seed
reference/authors_r_code/  R scripts of the dataset's authors
compose.yaml, Dockerfile   a small Spark cluster in Docker
```

## Running it

Everything runs from `main.ipynb`, on your own computer or on Kaggle. It finds out by itself where it is.

**On your computer**

1. Install Python 3.10 or newer and Java 17 or 21. The full run needs about 6 GB of free memory.
2. Install the dependencies: `pip install -r requirements.txt`
3. Download the [dataset](https://doi.org/10.6084/m9.figshare.22495141.v1) and save it as `data/raw/ChargingRecords.csv`.
4. Open `main.ipynb` and run its cells in order.

On Windows, use WSL or Kaggle, because Spark needs extra Hadoop files there.

**On Kaggle**

1. Upload `main.ipynb`, and add `ChargingRecords.csv` to it as an input.
2. Turn on Internet in the notebook settings, and choose a GPU to train XGBoost faster.
3. Run all cells. The notebook gets the code from GitHub and installs what is missing.

### What to change

| Setting | Where | Meaning |
|---|---|---|
| `MAX_ROWS` | `main.ipynb`, under "Settings" | `50` is a quick check that everything works. `None` uses the full dataset |
| `REPO`, `BRANCH` | `main.ipynb`, under "Settings" | Where Kaggle gets the code. Change them if you use a fork |
| `TRAIN_SHARE`, `VALIDATION_SHARE` | `src/config.py` | Size of the training and validation sets. The rest is for testing |
| `SEED` | `src/config.py` | Random seed, 42 for all results |
| `DRIVER_MEMORY` | `src/config.py` | Memory for Spark on your computer |
| Parameters to try | `make_models` in `src/train.py` | The values that are tuned for each model |

Kaggle uses the code on GitHub, so changes in `src` only count there after they are pushed.

### Where the results are

The results are saved in `results/full` for the full dataset, or for example `results/test_50_rows` for a small run: a report, the tables, 14 figures and the run log. On Kaggle, they are also packed into one zip to download. If a run stops halfway, running the notebook again skips the finished models.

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

The cluster runs `main.py`, which has the same stages as the notebook. With [Docker](https://docs.docker.com/get-started/get-docker/), a master and two workers run on one computer. No Python or Java is needed, but the cluster can use up to about 8 GB of memory.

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
