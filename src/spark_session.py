"""Create the Spark session, locally or on a cluster."""
from pyspark.sql import SparkSession

from src import config


def get_spark(app_name: str = "ev-demand-prediction") -> SparkSession:
    """Use the master given to spark-submit, or all local cores without one."""
    spark = (
        SparkSession.builder.appName(app_name)
        .config("spark.driver.memory", config.DRIVER_MEMORY)
        # The dataset is small, so Spark's default of 200 shuffle partitions is slow.
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.sql.session.timeZone", "Asia/Seoul")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark
