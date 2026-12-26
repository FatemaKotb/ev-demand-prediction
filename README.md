# Electric Vehicle Charging Demand Prediction with PySpark

A PySpark pipeline that predicts how much energy (kWh) an electric vehicle charging session will use at the moment the car plugs in. Five regression models and a stacking ensemble are compared with two simple baselines on 41,270 real charging sessions of identified users in South Korea. Each model is trained without the user's charging history (A) and with it (B), to measure how much past behaviour improves the predictions.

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

Open `main.ipynb` and run its cells in order. `MAX_ROWS = 50` under "Settings" is a quick check, and `MAX_ROWS = None` uses the full dataset. The report, tables and figures are saved in `results`.

### On your computer

Needs Python 3.10 or newer, Java 17 or 21, and about 6 GB of free memory for the full run. On Windows, use WSL or Kaggle.

1. Install the dependencies: `pip install -r requirements.txt`
2. Download the [dataset](https://doi.org/10.6084/m9.figshare.22495141.v1) and save it as `data/raw/ChargingRecords.csv`.

### On Kaggle

1. Upload `main.ipynb` and add `ChargingRecords.csv` as an input.
2. Turn on Internet, and choose a GPU to train XGBoost faster.

### On a Spark cluster

With [Docker](https://docs.docker.com/get-started/get-docker/), a master and two workers run on one computer, with the dataset in `data/raw`. This runs `main.py`, which has the same stages as the notebook.

```bash
docker compose up -d --build     # start the cluster, listed at http://localhost:8080
docker compose run --rm driver   # quick check, add --full for the full dataset
docker compose down              # stop the cluster
```

On several machines, with the dependencies installed on each one and the data on storage that all of them can read:

```bash
export EV_DATA_DIR=hdfs:///path/to/ev-demand   # the folder that holds raw/ChargingRecords.csv
spark-submit --master spark://MASTER:7077 --driver-memory 4g --executor-memory 4g main.py --full
```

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

## Credits

Dataset and R scripts: Baek, K., Lee, E. & Kim, J. *A dataset for multi-faceted analysis of electric vehicle charging transactions.* Scientific Data 11, 262 (2024). https://doi.org/10.1038/s41597-024-02942-9 (CC BY 4.0)

Code licensed under MIT.

## Contributors

| [<img src="https://github.com/FatemaKotb.png" width="80" alt="Fatema Kotb"/><br/>Fatema Kotb](https://github.com/FatemaKotb) | [<img src="https://github.com/chiz8622.png" width="80" alt="Chahd ElZalaki"/><br/>Chahd ElZalaki](https://github.com/chiz8622) |
|:-:|:-:|
