"""Stage 4: tune every model on the validation set, then predict the test set.

For each feature set and model:
1. fit every parameter combination on the training set,
2. keep the one with the lowest validation RMSE,
3. refit it and the preprocessing on training + validation, then predict the test set once.
"""
import json
import logging
import os
import platform
import subprocess
import time
import zlib
from datetime import datetime

import pandas as pd
import xgboost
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
STACK_FOLDS = 5

# XGBoost logs every fit by default, and warns about the GPU in local mode.
logging.getLogger("XGBoost-PySpark").setLevel(logging.ERROR)

KEYS = ["SessionID", "Demand", "has_history"]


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


def make_preprocessor(feature_set: str) -> Pipeline:
    """Fill gaps, encode the categories and scale. Never fitted on test data."""
    numeric, categorical = features.FEATURE_SETS[feature_set]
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


def describe(params: dict) -> str:
    return ", ".join(f"{p.name}={v}" for p, v in params.items())


def tune(estimator, grid: list, train: DataFrame, validation: DataFrame):
    """Try every combination. Returns the best model, its parameters, its error and all trials."""
    best, trials = None, []
    for params in grid:
        start = time.time()
        model = fit_model(estimator, train, params)
        error = rmse(predict(model, validation))
        trials.append({"parameters": describe(params), "validation_rmse": error,
                       "seconds": round(time.time() - start, 1)})
        if best is None or error < best[2]:
            best = (model, params, error)
    return *best, trials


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
    """Two simple guesses that every model has to beat.

    They see the same data as the models: training for the training and validation
    scores, and training + validation for the test scores.
    """
    before = train.agg(F.avg(config.TARGET)).first()[0]
    final = train.unionByName(validation).agg(F.avg(config.TARGET)).first()[0]
    parts = []
    for split, part, mean in (("train", train, before), ("validation", validation, before), ("test", test, final)):
        past = F.coalesce(F.col("avg_past_demand"), F.lit(mean))
        parts.append(label(part.withColumn("prediction", F.lit(mean)), "Baseline", BASELINES[0], split))
        parts.append(label(part.withColumn("prediction", past), "Baseline", BASELINES[1], split))
    return parts


def input_names(data: DataFrame) -> list[tuple[str, str]]:
    """Input and category behind every position of the feature vector."""
    attributes = data.schema["raw_features"].metadata["ml_attr"]["attrs"]
    names = {a["idx"]: a["name"] for group in attributes.values() for a in group}
    pairs = []
    for i in range(len(names)):
        name, _, category = names[i].partition("_vector_")
        pairs.append((name.removesuffix("_filled"), category))
    return pairs


def importance(model, name: str, data: DataFrame) -> dict:
    """Importance per original input: tree importance, or absolute coefficient.

    The inputs are scaled, so the coefficients can be compared. The parts of an
    encoded category are added up. Each model's values are scaled to sum to 1.
    """
    names = input_names(data)
    if name == "Linear Regression":
        values = [abs(v) for v in model.coefficients]
    elif name == "XGBoost":
        gains = model.get_feature_importances(importance_type="total_gain")
        values = [gains.get(f"f{i}", 0.0) for i in range(len(names))]
    else:
        values = model.featureImportances.toArray().tolist()
    totals = {}
    for (original, _), value in zip(names, values):
        totals[original] = totals.get(original, 0.0) + float(value)
    total = sum(totals.values())
    return {name: value / total if total else 0.0 for name, value in sorted(totals.items())}


def coefficients(model, scaler, data: DataFrame) -> list[dict]:
    """Linear Regression coefficients with their signs, in kWh.

    "per_unit" is the change for one unit of the input, and "per_std" for one
    standard deviation. Every category has its own column, so its
    coefficient is only compared with the other categories of the same input.
    """
    rows = [{"input": "Intercept", "category": "", "per_unit": float(model.intercept), "per_std": None,
             "compare_with": ""}]
    for (name, category), value, std in zip(input_names(data), model.coefficients, scaler.std):
        rows.append({"input": name, "category": category,
                     "per_unit": float(value / std) if std else 0.0, "per_std": float(value),
                     "compare_with": f"other {name} values" if category else ""})
    return rows


def stack(on_validation: dict, on_test: dict):
    """Learn how to combine the models from validation, then apply it to test.

    Weights can be negative, because the predictions of the models are very
    similar and the weights use the small differences between them.

    The validation predictions come from folds: each part is predicted by weights
    learned on the other parts. That gives stacking a fair validation score.
    """
    columns = [f"p{i}" for i in range(len(on_validation))]

    def side_by_side(parts: dict) -> DataFrame:
        joined = None
        for column, part in zip(columns, parts.values()):
            part = part.withColumnRenamed("prediction", column)
            joined = part if joined is None else joined.join(part.select("SessionID", column), "SessionID")
        return joined

    blender = Pipeline(stages=[
        VectorAssembler(inputCols=columns, outputCol="features"),
        # Not standardized, because every input is already in kWh and scaling would
        # exaggerate a model with almost constant predictions.
        LinearRegression(featuresCol="features", labelCol=config.TARGET, regParam=1.0,
                         standardization=False),
    ])
    validation = side_by_side(on_validation).withColumn(
        "fold", F.pmod(F.xxhash64("SessionID"), F.lit(STACK_FOLDS))).cache()
    folds = [
        predict(blender.fit(validation.filter(F.col("fold") != i)), validation.filter(F.col("fold") == i))
        for i in range(STACK_FOLDS) if validation.filter(F.col("fold") == i).count()
    ]
    model = blender.fit(validation)
    return folds, predict(model, side_by_side(on_test)), model


def run_id(spark: SparkSession, max_rows) -> str:
    """Name of a run. It changes with the rows, any input or the model settings.

    Finished models are only reused when all three are the same.
    """
    data = []
    for part in features.load_splits(spark):
        values = [F.round(name, 6) if kind == "double" else F.col(name) for name, kind in sorted(part.dtypes)]
        data.append(list(part.agg(F.count("*"), F.bit_xor(F.xxhash64(*values))).first()))
    settings = {
        name: [
            {p.name: v for p, v in estimator.extractParamMap().items()
             if p.name != "device" and isinstance(v, (int, float, str))},
            [{p.name: v for p, v in params.items()} for params in grid],
        ]
        for name, (estimator, grid) in make_models(max_rows is not None).items()
    }
    code = zlib.crc32(json.dumps(
        [checkpoints.VERSION, data, settings, features.FEATURE_SETS], sort_keys=True).encode())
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


def xgboost_device() -> str:
    """Name of the hardware that XGBoost trains on."""
    if config.DEVICE == "cpu":
        return "CPU"
    found = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                           capture_output=True, text=True)
    return f"GPU ({found.stdout.strip().splitlines()[0]})"


def save_settings(spark: SparkSession, max_rows) -> None:
    """Save the software, hardware and fixed settings of this run."""
    models = {name: estimator for name, (estimator, _) in make_models(max_rows is not None).items()}
    forest, boosting, xgb = (models[n] for n in ("Random Forest", "Gradient Boosting", "XGBoost"))
    test_share = 1 - config.TRAIN_SHARE - config.VALIDATION_SHARE
    settings = {
        "Rows requested": "all" if max_rows is None else max_rows,
        "Python": platform.python_version(),
        "Java": spark._jvm.java.lang.System.getProperty("java.version"),
        "Spark": spark.version,
        "Spark master": spark.sparkContext.master,
        "XGBoost": xgboost.__version__,
        "CPU cores": os.cpu_count(),
        "Spark driver memory": spark.conf.get("spark.driver.memory"),
        "Random seed": config.SEED,
        "Training / validation / test share": f"{config.TRAIN_SHARE:.2f} / {config.VALIDATION_SHARE:.2f} / {test_share:.2f}",
        "Data partitions": config.PARTITIONS,
        "Random Forest: trees": forest.getNumTrees(),
        "Gradient Boosting: trees": boosting.getMaxIter(),
        "XGBoost: trees": xgb.getOrDefault("n_estimators"),
        "XGBoost: rows and columns per tree": f"{xgb.getOrDefault('subsample')} and {xgb.getOrDefault('colsample_bytree')}",
    }
    report.save_table(pd.DataFrame(settings.items(), columns=["setting", "value"]), "run_settings")


def update_tables(run: str) -> pd.DataFrame:
    """Rewrite the tables about training from every finished model."""
    records = [r for r in checkpoints.finished(run) if r["model"] != BASELINE]
    importances = [
        {"feature_set": r["feature_set"], "model": r["model"], "input": name, "importance": value}
        for r in records for name, value in r["importance"].items()
    ]
    report.save_table(pd.DataFrame(importances), "importance")
    report.save_table(pd.DataFrame([
        {"feature_set": r["feature_set"], "model": r["model"], **trial,
         "chosen": trial["parameters"] == r["parameters"]}
        for r in records for trial in r.get("trials", [])
    ]), "tuning_trials")
    report.save_table(pd.DataFrame([
        {"feature_set": r["feature_set"], **row} for r in records for row in r.get("coefficients", [])
        if row["category"] != "__unknown"
    ]), "linear_coefficients")
    columns = ["feature_set", "model", "parameters", "trained_on", "seconds"]
    return report.save_table(pd.DataFrame(records, columns=columns), "chosen_parameters")


def run_experiment(spark: SparkSession, feature_set: str, max_rows=config.MAX_ROWS,
                   log=report.log) -> pd.DataFrame:
    """Train every model with one feature set, and save each one as soon as it is done.

    Models that are already finished are skipped, so after an interruption the
    same call continues where it stopped. Returns the parameters chosen so far.
    """
    config.set_run(max_rows)
    run = run_id(spark, max_rows)
    train, validation, test = features.load_splits(spark)
    if not checkpoints.find(run, "Baseline", BASELINE):
        save_model(run, "Baseline", BASELINE, baselines(train, validation, test))

    save_settings(spark, max_rows)
    models = make_models(max_rows is not None)
    todo = [name for name in models if not checkpoints.find(run, feature_set, name)]
    if len(todo) < len(models):
        print(f"{feature_set}: {len(models) - len(todo)} of {len(models)} models already finished")

    if todo:
        # Tuning learns from training only. The final models also learn from
        # validation, so their preprocessing is fitted again on both.
        both = train.unionByName(validation)
        tuning_steps = make_preprocessor(feature_set).fit(train)
        final_steps = make_preprocessor(feature_set).fit(both)
        ready = {
            name: steps.transform(part)
            .select(*KEYS, "raw_features", "features")
            .repartition(config.PARTITIONS, "SessionID").sortWithinPartitions("SessionID").cache()
            for name, steps, part in (
                ("train", tuning_steps, train), ("validation", tuning_steps, validation),
                ("both", final_steps, both), ("test", final_steps, test),
            )
        }
        for name in todo:
            start = time.time()
            estimator, grid = models[name]
            model, params, error, trials = tune(estimator, grid, ready["train"], ready["validation"])
            final = fit_model(estimator, ready["both"], params)
            extra = {"importance": importance(final, name, ready["both"]), "trials": trials}
            if name == "Linear Regression":
                extra["coefficients"] = coefficients(final, final_steps.stages[-1], ready["both"])
            seconds = round(time.time() - start, 1)
            save_model(
                run, feature_set, name,
                [label(predict(model, ready["train"]), feature_set, name, "train"),
                 label(predict(model, ready["validation"]), feature_set, name, "validation"),
                 label(predict(final, ready["test"]), feature_set, name, "test")],
                PipelineModel(stages=[*final_steps.stages, final]),
                parameters=describe(params), validation_rmse=error, seconds=seconds,
                trained_on=xgboost_device() if name == "XGBoost" else "CPU", **extra,
            )
            update_tables(run)
            log(f"{feature_set:<18} {name:<18} validation RMSE {error:6.2f}  ({seconds:.0f}s, saved)")
        for cached in ready.values():
            cached.unpersist()

    if todo or not checkpoints.find(run, feature_set, STACK):
        saved = {name: spark.read.parquet(checkpoints.predictions_path(run, feature_set, name))
                 for name in models}
        by_split = {
            split: {name: part.filter(F.col("split") == split).select(*KEYS, "prediction")
                    for name, part in saved.items()}
            for split in ("validation", "test")
        }
        folds, stacked, blender = stack(by_split["validation"], by_split["test"])
        weights = blender.stages[-1].coefficients
        save_model(
            run, feature_set, STACK,
            [*(label(fold, feature_set, STACK, "validation") for fold in folds),
             label(stacked, feature_set, STACK, "test")], blender,
            parameters=", ".join(f"{n}={w:.2f}" for n, w in zip(models, weights)),
            trained_on="CPU", seconds=None, importance={},
        )
        log(f"{feature_set:<18} {STACK:<18} saved")

    chosen = update_tables(run)
    chosen = chosen[chosen["feature_set"] == feature_set]
    return chosen.drop(columns="feature_set").set_index("model")


def run(spark: SparkSession, max_rows=config.MAX_ROWS) -> None:
    """Run both experiments."""
    report.log(f"XGBoost runs on: {config.DEVICE}")
    for feature_set in features.FEATURE_SETS:
        run_experiment(spark, feature_set, max_rows)
