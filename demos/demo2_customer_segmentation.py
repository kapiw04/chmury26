from pyspark.ml import Pipeline
from pyspark.ml.clustering import KMeans
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.sql import functions as F

from demos.common import demo_session, read_sample


def run_demo2(spark):
    print("\nDemo 2. Skalowanie cech przed KMeans")
    customers = read_sample(spark, "ecommerce_rfm.csv")
    features = ["recency_days", "total_spend_usd"]
    segments = Pipeline(stages=[
        VectorAssembler(inputCols=features, outputCol="raw"),
        StandardScaler(inputCol="raw", outputCol="features"),
        KMeans(k=2, seed=42),
    ]).fit(customers)

    grouped = segments.transform(customers)
    grouped.select("raw", "features").show(3, truncate=False)
    grouped.groupBy("prediction").agg(
        F.round(F.avg("recency_days"), 1).alias("avg_days_since_purchase"),
        F.round(F.avg("total_spend_usd"), 2).alias("avg_spend_usd"),
    ).orderBy("prediction").show()


if __name__ == "__main__":
    with demo_session() as spark:
        run_demo2(spark)
