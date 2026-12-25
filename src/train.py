"""Stage 4: tune every model on the validation set, then predict the test set.

For each feature set and model:
1. fit every parameter combination on the training set,
2. keep the one with the lowest validation RMSE,
3. refit it on training + validation, then predict the test set once.
"""
import json
import logging
import time
import zlib
from datetime import datetime

import pandas as pd
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import Imputer, OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
from pyspark.ml.regression import (
    DecisionTreeRegressor, GBTRegressor, LinearRegression, RandomForestRegressor,
)
from pyspark.ml.tuning import ParamGridBuilder
from pyspark.sql import DataFrame, SparkSession, functions as F
from xgboost.spark import SparkXGBRegressor

from src import checkpoints, config, features, report

BASELINES = ["Mean baseline", "Past average baseline"]
BASELINE = "Baselines"
STACK = "Stacking"
# XGBoost logs every fit by default, and warns about the GPU in local mode.
logging.getLogger("XGBoost-PySpark").setLevel(logging.ERROR)

KEYS = ["SessionID", "Demand", "has_history", "cluster"]


def make_models(quick: bool) -> dict:
    """Each model with the parameter combinations to try. Quick runs try fewer."""
    common = {"featuresCol": "features", "labelCol": config.TARGET}
    seeded = {**common, "seed": config.SEED}

    linear = LinearRegression(**common, maxIter=100)
    tree = DecisionTreeRegressor(**seeded)
    forest = RandomForestRegressor(**seeded, numTrees=10 if quick else 100)
    boosting = GBTRegressor(**seeded, maxIter=5 if quick else 50)
    xgb = SparkXGBRegressor(
        features_col="features", label_col=config.TARGET, num_workers=1,
        device=config.DEVICE,
        random_state=config.SEED, n_estimators=20 if quick else 300,
        subsample=0.8, colsample_bytree=0.8,
        verbosity=0, verbose=False,
    )

    def grid(options: dict):
        builder = ParamGridBuilder()
        for i, (param, values) in enumerate(options.items()):
            # A quick run tries two values of the first parameter and one of the rest.
            builder = builder.addGrid(param, values[:2 if i == 0 else 1] if quick else values)
        return builder.build()

    return {
        "Linear Regression": (linear, grid({
            linear.regParam: [0.0, 0.1, 1.0], linear.elasticNetParam: [0.0, 0.5]})),
        "Regression Tree": (tree, grid({
            tree.maxDepth: [5, 8, 11], tree.minInstancesPerNode: [20, 5]})),
        "Random Forest": (forest, grid({
            forest.maxDepth: [6, 10, 13]})),
        "Gradient Boosting": (boosting, grid({
            boosting.maxDepth: [3, 5], boosting.stepSize: [0.1, 0.05]})),
        "XGBoost": (xgb, grid({
            xgb.max_depth: [3, 5, 7], xgb.learning_rate: [0.1, 0.03]})),
    }


def make_preprocessor(train: DataFrame, feature_set: str) -> Pipeline:
    """Fill gaps, encode the categories and scale. Fitted on training data only."""
    numeric, categorical = features.FEATURE_SETS[feature_set]
    numeric = [c for c in numeric if c in train.columns]
    categorical = [c for c in categorical if c in train.columns]
    indexed = [f"{c}_index" for c in categorical]
    encoded = [f"{c}_vector" for c in categorical]
    filled = [f"{c}_filled" for c in numeric]
    return Pipeline(stages=[
        Imputer(inputCols=numeric, outputCols=filled, strategy="median"),
        StringIndexer(inputCols=categorical, outputCols=indexed, handleInvalid="keep"),
        OneHotEncoder(inputCols=indexed, outputCols=encoded, handleInvalid="keep"),
        VectorAssembler(inputCols=filled + encoded, outputCol="raw_features"),
        StandardScaler(inputCol="raw_features", outputCol="features"),
    ])


def rmse(predictions: DataFrame) -> float:
    return RegressionEvaluator(labelCol=config.TARGET, metricName="rmse").evaluate(predictions)


def fit_model(estimator, train: DataFrame, params: dict | None = None):
    """Fit one model with one set of parameters."""
    return estimator.fit(train, params) if params else estimator.fit(train)


def tune(estimator, grid: list, train: DataFrame, validation: DataFrame):
    """Try every combination. Returns the best model, its parameters and its error."""
    best = None
    for params in grid:
        model = fit_model(estimator, train, params)
        error = rmse(predict(model, validation))
        if best is None or error < best[2]:
            best = (model, params, error)
    return best


def predict(model, data: DataFrame) -> DataFrame:
    """Predict, and replace impossible negative energy with 0."""
    return (
        model.transform(data)
        .withColumn("prediction", F.greatest(F.col("prediction").cast("double"), F.lit(0.0)))
        .select(*KEYS, "prediction")
    )


def label(predictions: DataFrame, feature_set: str, model: str, split: str) -> DataFrame:
    return predictions.select(
        *KEYS, "prediction", F.lit(feature_set).alias("feature_set"),
        F.lit(model).alias("model"), F.lit(split).alias("split"),
    )


def baselines(train: DataFrame, validation: DataFrame, test: DataFrame) -> list[DataFrame]:
    """Two simple guesses that every model has to beat."""
    mean = train.agg(F.avg(config.TARGET)).first()[0]
    guesses = {
        "Mean baseline": F.lit(mean),
        "Past average baseline": F.coalesce(F.col("avg_past_demand"), F.lit(mean)),
    }
    return [
        label(part.withColumn("prediction", guess), "Baseline", name, split)
        for name, guess in guesses.items()
        for split, part in (("train", train), ("validation", validation), ("test", test))
    ]


def importance(model, name: str, data: DataFrame) -> dict:
    """Importance per original input: tree importance, or absolute coefficient.

    The inputs are scaled, so the coefficients can be compared. The parts of an
    encoded category are added up. Each model's values are scaled to sum to 1.
    """
    if name == "Linear Regression":
        values = [abs(v) for v in model.coefficients]
    elif name == "XGBoost":
        gains = model.get_feature_importances(importance_type="total_gain")
        values = [gains.get(f"f{i}", 0.0) for i in range(len(data.first()["features"]))]
    else:
        values = model.featureImportances.toArray().tolist()
    attributes = data.schema["raw_features"].metadata["ml_attr"]["attrs"]
    names = {a["idx"]: a["name"] for group in attributes.values() for a in group}
    originals = [names[i].split("_vector_")[0].removesuffix("_filled") for i in range(len(values))]
    table = pd.DataFrame({"input": originals, "importance": values}).groupby("input", as_index=False).sum()
    total = table["importance"].sum()
    return {row.input: float(row.importance / total) if total else 0.0 for row in table.itertuples()}


def stack(on_validation: dict, on_test: dict):
    """Learn how much to trust each model from validation, then apply it to test."""
    columns = [f"p{i}" for i in range(len(on_validation))]

    def side_by_side(parts: dict) -> DataFrame:
        joined = None
        for column, part in zip(columns, parts.values()):
            part = part.withColumnRenamed("prediction", column)
            joined = part if joined is None else joined.join(part.select("SessionID", column), "SessionID")
        return joined

    model = Pipeline(stages=[
        VectorAssembler(inputCols=columns, outputCol="features"),
        # Every input is already in kWh. Standardizing would blow up a model whose
        # predictions are almost constant.
        LinearRegression(featuresCol="features", labelCol=config.TARGET, regParam=1.0,
                         standardization=False),
    ]).fit(side_by_side(on_validation))
    return predict(model, side_by_side(on_test)), model


def run_id(spark: SparkSession, max_rows) -> str:
    """Name of a run. It changes with the rows, the data or the model settings.

    Finished models are only reused when all three are the same.
    """
    data = [
        list(part.agg(F.count("*"), F.bit_xor(F.xxhash64("SessionID", "Demand", "cluster"))).first())
        for part in features.load_splits(spark)
    ]
    settings = {
        name: [
            {p.name: v for p, v in estimator.extractParamMap().items()
             if p.name != "device" and isinstance(v, (int, float, str))},
            [{p.name: v for p, v in params.items()} for params in grid],
        ]
        for name, (estimator, grid) in make_models(max_rows is not None).items()
    }
    code = zlib.crc32(json.dumps([data, settings, features.FEATURE_SETS], sort_keys=True).encode())
    return f"{'all' if max_rows is None else max_rows}_rows_{code:08x}"


def save_model(run: str, feature_set: str, name: str, parts: list[DataFrame], model=None, **details) -> None:
    """Save the predictions, then the model, then the record that marks it finished."""
    together = parts[0]
    for part in parts[1:]:
        together = together.unionByName(part)
    together.coalesce(1).write.mode("overwrite").parquet(
        checkpoints.predictions_path(run, feature_set, name))
    if model is not None:
        model.write().overwrite().save(checkpoints.model_path(run, feature_set, name))
    checkpoints.save(run, {
        "feature_set": feature_set, "model": name, **details,
        "finished": datetime.now().isoformat(timespec="microseconds"),
    })


def update_tables(run: str) -> pd.DataFrame:
    """Rewrite the parameter and importance tables from every finished model."""
    records = [r for r in checkpoints.finished(run) if r["model"] != BASELINE]
    importances = [
        {"feature_set": r["feature_set"], "model": r["model"], "input": name, "importance": value}
        for r in records for name, value in r["importance"].items()
    ]
    report.save_table(pd.DataFrame(importances), "importance")
    columns = ["feature_set", "model", "parameters", "seconds"]
    return report.save_table(pd.DataFrame(records, columns=columns), "chosen_parameters")


def run_experiment(spark: SparkSession, feature_set: str, max_rows=config.MAX_ROWS,
                   log=report.log) -> pd.DataFrame:
    """Train every model with one feature set, and save each one as soon as it is done.

    Models that are already finished are skipped, so after an interruption the
    same call continues where it stopped. Returns the parameters chosen so far.
    """
    run = run_id(spark, max_rows)
    train, validation, test = features.load_splits(spark)
    if not checkpoints.find(run, "Baseline", BASELINE):
        save_model(run, "Baseline", BASELINE, baselines(train, validation, test))

    models = make_models(max_rows is not None)
    todo = [name for name in models if not checkpoints.find(run, feature_set, name)]
    for name in models:
        if name not in todo:
            log(f"{feature_set:<28} {name:<18} already finished, skipped")

    if todo:
        preprocessor = make_preprocessor(train, feature_set).fit(train)
        ready = {
            name: preprocessor.transform(part)
            .select(*KEYS, "raw_features", "features")
            .repartition(config.PARTITIONS, "SessionID").sortWithinPartitions("SessionID").cache()
            for name, part in (("train", train), ("validation", validation), ("test", test))
        }
        both = ready["train"].unionByName(ready["validation"]).coalesce(config.PARTITIONS).cache()
        both.count()
        for name in todo:
            start = time.time()
            estimator, grid = models[name]
            model, params, error = tune(estimator, grid, ready["train"], ready["validation"])
            final = fit_model(estimator, both, params)
            table = importance(final, name, ready["train"])
            seconds = round(time.time() - start, 1)
            save_model(
                run, feature_set, name,
                [label(predict(model, ready["train"]), feature_set, name, "train"),
                 label(predict(model, ready["validation"]), feature_set, name, "validation"),
                 label(predict(final, ready["test"]), feature_set, name, "test")],
                PipelineModel(stages=[*preprocessor.stages, final]),
                parameters=", ".join(f"{p.name}={v}" for p, v in params.items()),
                validation_rmse=error, seconds=seconds, importance=table,
            )
            update_tables(run)
            log(f"{feature_set:<28} {name:<18} validation RMSE {error:6.2f}  ({seconds:.0f}s, saved)")
        for cached in (*ready.values(), both):
            cached.unpersist()

    if todo or not checkpoints.find(run, feature_set, STACK):
        saved = {name: spark.read.parquet(checkpoints.predictions_path(run, feature_set, name))
                 for name in models}
        by_split = {
            split: {name: part.filter(F.col("split") == split).select(*KEYS, "prediction")
                    for name, part in saved.items()}
            for split in ("validation", "test")
        }
        stacked, blender = stack(by_split["validation"], by_split["test"])
        weights = blender.stages[-1].coefficients
        save_model(
            run, feature_set, STACK, [label(stacked, feature_set, STACK, "test")], blender,
            parameters=", ".join(f"{n}={w:.2f}" for n, w in zip(models, weights)),
            seconds=None, importance={},
        )
        log(f"{feature_set:<28} {STACK:<18} saved")

    chosen = update_tables(run)
    chosen = chosen[chosen["feature_set"] == feature_set]
    return chosen.drop(columns="feature_set").set_index("model")


def run(spark: SparkSession, max_rows=config.MAX_ROWS) -> None:
    """Run every experiment."""
    report.log(f"XGBoost runs on: {config.DEVICE}")
    for feature_set in features.FEATURE_SETS:
        run_experiment(spark, feature_set, max_rows)
