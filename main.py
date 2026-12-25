"""Run every stage in order.

    python main.py                    quick check with config.MAX_ROWS rows
    python main.py --max-rows 20000   any other size
    python main.py --full             the full dataset
"""
import argparse
import time

from src import config, evaluate, explore, features, prepare, train
from src.spark_session import get_spark


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict the energy of EV charging sessions.")
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--max-rows", type=int, default=config.MAX_ROWS)
    size.add_argument("--full", action="store_true", help="use every row")
    args = parser.parse_args()
    max_rows = None if args.full else args.max_rows

    spark = get_spark()
    begin = time.time()

    def stage(title: str) -> None:
        print(f"\n=== {title} ({time.time() - begin:.0f}s) ===", flush=True)

    stage("1. Prepare")
    data, steps = prepare.run(spark, max_rows=max_rows)
    for step, rows in steps.items():
        print(f"{step:<36}{rows:>8,}")

    stage("2. Explore")
    print(explore.run(data).to_string())

    stage("3. Build inputs, split and group users")
    groups = features.run(data)
    if groups["best_k"]:
        print(groups["user_groups"].to_string(index=False))

    stage("4. Train")
    train.run(spark, max_rows=max_rows)

    stage("5. Evaluate")
    result = evaluate.run(spark, max_rows=max_rows)
    winner = result["winner"]
    print("Test RMSE (kWh)\n", evaluate.test_table(result["scores"]).round(2).to_string())
    print(f"\nChosen on validation: {winner['model']} with {winner['feature_set']}")
    print(evaluate.pick(result["scores"], winner)[["rmse", "mae", "r2"]].round(3).to_string(index=False))

    stage("Done")
    spark.stop()


if __name__ == "__main__":
    main()
