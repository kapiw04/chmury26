from __future__ import annotations

import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

from pyspark.sql import SparkSession


PROJECT_ROOT = Path("/app") if Path("/app/demos").exists() else Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "generated"


def ensure_datasets(scale: float) -> None:
    filenames = ("cloud_saas_churn.csv", "ecommerce_rfm.csv", "it_support_tickets.csv")
    if all((DATA_DIR / name).is_file() for name in filenames):
        return
    print(f"[DataGen] Generating synthetic datasets (scale={scale})...")
    subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "data" / "generate_datasets.py"), "--scale", str(scale)],
        check=True,
    )


@contextmanager
def demo_session():
    ensure_datasets(float(os.environ.get("DEMO_SCALE", "1.0")))
    spark = create_spark_session("SparkML-Live")
    try:
        yield spark
    finally:
        spark.stop()


def read_sample(spark, filename):
    data = spark.read.csv(str(DATA_DIR / filename), header=True, inferSchema=True)
    return data.sample(0.1, seed=42)


def create_spark_session(app_name: str = "SparkML-Referat") -> SparkSession:
    shuffle_parts = os.environ.get("SPARK_SHUFFLE_PARTITIONS", "8")
    spark = (
        SparkSession.builder.appName(app_name)
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", shuffle_parts)
        .config("spark.driver.memory", "2g")
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.ui.port", "4040")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark
