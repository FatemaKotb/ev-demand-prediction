# Electric Vehicle Charging Demand Prediction with PySpark

A PySpark pipeline that predicts how much energy (kWh) an electric vehicle charging session will use at the moment the car plugs in. It compares five regression models and a stacking ensemble with two simple baselines.

We train each model without the user's charging history (A) and with it (B), to measure how much past behaviour improves the predictions. The data has 41,270 real charging sessions from South Korea. We leave out sessions without a user ID (43% of the original data), because they have no charging history.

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
results/full/              report, tables and figures of the full run
reference/authors_r_code/  R scripts of the dataset's authors
compose.yaml, Dockerfile   a small Spark cluster in Docker
requirements.txt           Python packages
```

## Running it

### On Kaggle

1. Upload `main.ipynb` and add [the dataset](https://www.kaggle.com/datasets/vishonika/ev-charging-transactions-south-korea-2021-22) as an input.
2. Turn on Internet and choose a GPU in the notebook settings.
3. Run all the cells, first as a quick check with 50 rows (`MAX_ROWS = 50`), then on the full dataset (`MAX_ROWS = None`).
4. Download the results as one zip from the notebook's output.

### On Docker

1. Save [the dataset](https://www.kaggle.com/datasets/vishonika/ev-charging-transactions-south-korea-2021-22) as `data/raw/ChargingRecords.csv`.
2. Start the cluster. The page http://localhost:8080 shows whether both workers are running.

   ```bash
   docker compose up -d --build
   ```

3. Run the project, first as a quick check with 50 rows, then on the full dataset. The results are saved in `results`.

   ```bash
   docker compose run --rm driver
   docker compose run --rm driver --full
   ```

   The quick check fits in about 3 GB of Docker memory. The full dataset needs more: put `SPARK_MEMORY=2g` in a file called `.env` before starting the cluster.

4. Stop the cluster.

   ```bash
   docker compose down
   ```

## Results

Test-set performance on the full dataset. The models are tested on the newest 15% of the sessions, which they never saw in training. RMSE and MAE are in kWh, where lower is better. For R², higher is better.

### Baselines

Two simple guesses without any model: the average energy of past sessions, and the user's own past average. We use them to check that the models are worth training.

| Baseline | RMSE | MAE | R² |
|---|---|---|---|
| Mean energy | 13.91 | 10.93 | 0.000 |
| User's past average | 11.06 | 7.79 | 0.367 |

### A: basic inputs

The models only know the time, the location and the charger. They know nothing about the user.

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Linear Regression | 13.27 | 10.16 | 0.090 |
| Regression Tree | 13.11 | 9.85 | 0.111 |
| Random Forest | 13.00 | 9.82 | 0.127 |
| Gradient Boosting | 13.07 | 9.84 | 0.117 |
| XGBoost | **12.98** | **9.78** | **0.129** |
| Stacking | **12.98** | 9.82 | **0.129** |

### B: basic inputs and charging history

The same models also know the user's earlier sessions, such as how many there were and how much energy they used. We compare these results with A to measure what history adds.

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Linear Regression | 10.72 | 7.73 | 0.405 |
| Regression Tree | 10.52 | 7.47 | 0.428 |
| Random Forest | 10.16 | 7.19 | 0.467 |
| Gradient Boosting | 10.23 | 7.24 | 0.459 |
| XGBoost | 10.14 | **7.13** | 0.469 |
| Stacking | **10.11** | **7.13** | **0.471** |

## Credits

Dataset and R scripts: Baek, K., Lee, E. & Kim, J. *A dataset for multi-faceted analysis of electric vehicle charging transactions.* Scientific Data 11, 262 (2024). https://doi.org/10.1038/s41597-024-02942-9 (CC BY 4.0)

Code licensed under MIT.

## Contributors

| [<img src="https://github.com/FatemaKotb.png" width="80" alt="Fatema Kotb"/><br/>Fatema Kotb](https://github.com/FatemaKotb) | [<img src="https://github.com/chiz8622.png" width="80" alt="Chahd ElZalaki"/><br/>Chahd ElZalaki](https://github.com/chiz8622) |
|:-:|:-:|
