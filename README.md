# Electric Vehicle Charging Demand Prediction with PySpark

A PySpark pipeline that predicts how much energy (kWh) an electric vehicle charging session will use at the moment the car plugs in. Five regression models and a stacking ensemble are compared with two simple baselines on 41,270 real charging sessions from South Korea. Sessions without a user ID (43% of the data) are left out, because they have no charging history. Each model is trained without the user's charging history (A) and with it (B), to measure how much past behaviour improves the predictions.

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
requirements.txt           Python packages
```

## Running it

Dataset: [EV Charging Transactions South Korea 2021-22](https://www.kaggle.com/datasets/vishonika/ev-charging-transactions-south-korea-2021-22).

Open `main.ipynb` and run its cells in order. `MAX_ROWS = 50` under "Settings" is a quick check, and `MAX_ROWS = None` uses the full dataset. The report, tables and figures are saved in `results`. To run it on your own computer, the notebook's first cell lists what to install.

### On Kaggle

1. Upload `main.ipynb` and add the dataset as an input.
2. Turn on Internet, and choose a GPU to train XGBoost faster.

### On a Spark cluster

Docker runs a small cluster on one computer: a master and two workers. It uses `main.py`, which has the same stages as the notebook.

**Configuration**, in `compose.yaml`:

| Setting | Value | Change it in |
|---|---|---|
| Workers | 2 | `replicas` |
| Cores per worker | 2 | `--cores` |
| Memory per worker | 2 GB | `--memory` and `--executor-memory` |
| Driver memory | 2 GB | `--driver-memory` |

**Steps**

1. Save the dataset as `data/raw/ChargingRecords.csv`.
2. Start the cluster. The workers are listed at http://localhost:8080.

   ```bash
   docker compose up -d --build
   ```

3. Run the project, first as a quick check with 50 rows, then on the full dataset.

   ```bash
   docker compose run --rm driver
   docker compose run --rm driver --full
   ```

4. Stop the cluster.

   ```bash
   docker compose down
   ```

## Results

Test-set performance on the full dataset. The models are tested on the newest 15% of the sessions, which they never saw in training. RMSE and MAE are in kWh, where lower is better. For R², higher is better.

### Baselines

Two simple guesses without any model: the average energy of past sessions, and the user's own past average. A useful model has to beat both.

| Baseline | RMSE | MAE | R² |
|---|---|---|---|
| Mean energy | | | |
| User's past average | | | |

### A: basic inputs

The models only know the time, the location and the charger. They know nothing about the user.

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Linear Regression | | | |
| Regression Tree | | | |
| Random Forest | | | |
| Gradient Boosting | | | |
| XGBoost | | | |
| Stacking | | | |

### B: basic inputs and charging history

The same models also know the user's earlier sessions, such as how many there were and how much energy they used. The difference from A shows what history adds.

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Linear Regression | | | |
| Regression Tree | | | |
| Random Forest | | | |
| Gradient Boosting | | | |
| XGBoost | | | |
| Stacking | | | |

## Credits

Dataset and R scripts: Baek, K., Lee, E. & Kim, J. *A dataset for multi-faceted analysis of electric vehicle charging transactions.* Scientific Data 11, 262 (2024). https://doi.org/10.1038/s41597-024-02942-9 (CC BY 4.0)

Code licensed under MIT.

## Contributors

| [<img src="https://github.com/FatemaKotb.png" width="80" alt="Fatema Kotb"/><br/>Fatema Kotb](https://github.com/FatemaKotb) | [<img src="https://github.com/chiz8622.png" width="80" alt="Chahd ElZalaki"/><br/>Chahd ElZalaki](https://github.com/chiz8622) |
|:-:|:-:|
