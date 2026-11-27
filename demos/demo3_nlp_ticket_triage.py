import os

from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.feature import HashingTF, IDF, IndexToString, StringIndexer, Tokenizer

from demos.common import demo_session, read_sample


def run_demo3(spark):
    print("\nDemo 3. Tekst jako wejście potoku Spark ML")
    tickets = read_sample(spark, "it_support_tickets.csv")
    labels = StringIndexer(inputCol="category", outputCol="label").fit(tickets)
    ticket_model = Pipeline(stages=[
        Tokenizer(inputCol="text", outputCol="words"),
        HashingTF(inputCol="words", outputCol="tf", numFeatures=2048),
        IDF(inputCol="tf", outputCol="features"),
        LogisticRegression(maxIter=15),
        IndexToString(inputCol="prediction", outputCol="queue", labels=labels.labels),
    ]).fit(labels.transform(tickets))

    text = os.environ.get("DEMO_TICKET", "Please refund the duplicate credit card charge.")
    ticket = spark.createDataFrame([(text,)], ["text"])
    ticket_model.transform(ticket).select("text", "words", "queue").show(truncate=False)


if __name__ == "__main__":
    with demo_session() as spark:
        run_demo3(spark)
