"""Stage 4: tune every model on the validation set, then predict the test set.

For each feature set and model:
1. fit every parameter combination on the training set,
2. keep the one with the lowest validation RMSE,
3. refit it on training + validation, then predict the test set once.
"""
import logging
import time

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

from src import config, features, report

BASELINES = ["Mean baseline", "Past average baseline"]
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


def predict(model, data: DataFrame, keep=()) -> DataFrame:
    """Predict, and replace impossible negative energy with 0."""
    return (
        model.transform(data)
        .withColumn("prediction", F.greatest(F.col("prediction").cast("double"), F.lit(0.0)))
        .select(*KEYS, "prediction", *keep)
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


def importance(model, feature_set: str, name: str, data: DataFrame) -> pd.DataFrame:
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
    table["importance"] = table["importance"] / total if total else 0.0
    table.insert(0, "model", name)
    table.insert(0, "feature_set", feature_set)
    return table


def stack(on_validation: dict, on_test: dict):
    """Learn how much to trust each model from validation, then apply it to test."""
    def side_by_side(parts: dict) -> DataFrame:
        names = list(parts)
        joined = None
        for i, name in enumerate(names):
            part = parts[name].withColumnRenamed("prediction", f"p{i}")
            joined = part if joined is None else joined.join(part.select("SessionID", f"p{i}"), "SessionID")
        return VectorAssembler(
            inputCols=[f"p{i}" for i in range(len(names))], outputCol="features").transform(joined)

    blender = LinearRegression(featuresCol="features", labelCol=config.TARGET, regParam=1.0)
    model = blender.fit(side_by_side(on_validation))
    return predict(model, side_by_side(on_test)), model


def run(spark: SparkSession, max_rows=config.MAX_ROWS, log=print) -> pd.DataFrame:
    """Run all experiments, save the predictions and return the chosen parameters."""
    quick = max_rows is not None
    train, validation, test = (part.cache() for part in features.load_splits(spark))
    log(f"XGBoost runs on: {config.DEVICE}")
    log(f"train {train.count():,} | validation {validation.count():,} | test {test.count():,}")

    predictions = baselines(train, validation, test)
    chosen, importances = [], []
    best = (float("inf"), None, None, None)

    for feature_set in features.FEATURE_SETS:
        preprocessor = make_preprocessor(train, feature_set).fit(train)
        ready = {
            name: preprocessor.transform(part)
            .select(*KEYS, "raw_features", "features")
            .repartition(config.PARTITIONS, "SessionID").sortWithinPartitions("SessionID").cache()
            for name, part in (("train", train), ("validation", validation), ("test", test))
        }
        both = ready["train"].unionByName(ready["validation"]).coalesce(config.PARTITIONS).cache()
        both.count()
        on_validation, on_test = {}, {}

        for name, (estimator, grid) in make_models(quick).items():
            start = time.time()
            model, params, error = tune(estimator, grid, ready["train"], ready["validation"])
            final = fit_model(estimator, both, params)
            on_validation[name] = predict(model, ready["validation"]).cache()
            on_test[name] = predict(final, ready["test"]).cache()
            predictions += [
                label(predict(model, ready["train"]), feature_set, name, "train"),
                label(on_validation[name], feature_set, name, "validation"),
                label(on_test[name], feature_set, name, "test"),
            ]
            importances.append(importance(final, feature_set, name, ready["train"]))
            seconds = time.time() - start
            chosen.append({
                "feature_set": feature_set, "model": name,
                "parameters": ", ".join(f"{p.name}={v}" for p, v in params.items()),
                "seconds": round(seconds, 1),
            })
            log(f"{feature_set:<28} {name:<18} validation RMSE {error:6.2f}  ({seconds:.0f}s)")
            if error < best[0]:
                best = (error, feature_set, name, PipelineModel(stages=[*preprocessor.stages, final]))

        stacked, blender = stack(on_validation, on_test)
        predictions.append(label(stacked, feature_set, STACK, "test"))
        weights = ", ".join(f"{n}={w:.2f}" for n, w in zip(on_validation, blender.coefficients))
        chosen.append({"feature_set": feature_set, "model": STACK, "parameters": weights, "seconds": None})

        # Save now, then free the memory before the next feature set.
        save_predictions(predictions, first=feature_set == next(iter(features.FEATURE_SETS)))
        predictions = []
        for cached in (*ready.values(), both, *on_validation.values(), *on_test.values()):
            cached.unpersist()

    log(f"Best on validation: {best[2]} with {best[1]}")
    best[3].write().overwrite().save(f"{config.MODELS}/best")
    report.save_table(pd.concat(importances), "importance")
    return report.save_table(pd.DataFrame(chosen), "chosen_parameters")


def save_predictions(parts: list[DataFrame], first: bool) -> None:
    together = parts[0]
    for part in parts[1:]:
        together = together.unionByName(part)
    mode = "overwrite" if first else "append"
    together.coalesce(2).write.mode(mode).parquet(f"{config.PROCESSED}/predictions")
