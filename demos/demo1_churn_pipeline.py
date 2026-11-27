from pathlib import Path
from tempfile import TemporaryDirectory

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.feature import Imputer, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from demos.common import demo_session, read_sample


def run_demo1(spark):
    print("\nDemo 1. Zapis i ponowne użycie PipelineModel")
    train = read_sample(spark, "cloud_saas_churn.csv")
    features = ["tenure_months", "days_since_last_login", "nps_filled"]
    pipeline = Pipeline(stages=[
        Imputer(inputCol="nps_score", outputCol="nps_filled", strategy="median"),
        VectorAssembler(inputCols=features, outputCol="features"),
        LogisticRegression(labelCol="churned", maxIter=10),
    ])
    model = pipeline.fit(train)

    accounts = spark.createDataFrame(
        # Nazwa konta, długość stazu, dni od ostatniego logowania, ocena zadowolenia klienta
        [
            ("A", 3.0, 24.0, None), 
            ("B", 36.0, 2.0, 8.0)
        ],
        ["account", "tenure_months", "days_since_last_login", "nps_score"],
    )
    with TemporaryDirectory(prefix="spark-ml-demo-") as directory:
        model_path = str(Path(directory) / "churn")
        model.save(model_path)
        reloaded = PipelineModel.load(model_path)

        stages = ", ".join(type(stage).__name__ for stage in reloaded.stages)
        print(f"Etapy wczytanego potoku: {stages}")
        result = reloaded.transform(accounts)
        result.select(
            "account", "nps_score", "nps_filled", "features",
            F.round(100 * vector_to_array("probability")[1], 1).alias("churn_pct"),
        ).show()


if __name__ == "__main__":
    with demo_session() as spark:
        run_demo1(spark)
