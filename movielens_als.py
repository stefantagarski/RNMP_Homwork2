from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, IntegerType, LongType
from pyspark.ml.recommendation import ALS
from pyspark.ml.evaluation import RegressionEvaluator
import numpy as np
from surprise import Dataset, SVD, NMF, KNNBasic
from surprise.model_selection import cross_validate


def load_data(spark):
    schema = StructType([
        StructField("userId", IntegerType(), True),
        StructField("movieId", IntegerType(), True),
        StructField("rating", IntegerType(), True),
        StructField("timestamp", LongType(), True)
    ])

    ratings = spark.read.csv(
        "ml-100k/u.data",
        sep="\t",
        schema=schema
    )

    print("+------+-------+------+---------+")
    print("|userId|movieId|rating|timestamp|")
    print("+------+-------+------+---------+")
    ratings.show(5)

    return ratings


def train_als_model(ratings):
    train, test = ratings.randomSplit([0.8, 0.2], seed=42)

    als = ALS(
        userCol="userId",
        itemCol="movieId",
        ratingCol="rating",
        rank=8,
        maxIter=10,
        regParam=0.1,
        coldStartStrategy="drop"
    )

    model = als.fit(train)
    predictions = model.transform(test)

    return model, predictions, test


def evaluate_model(predictions):
    evaluator = RegressionEvaluator(
        metricName="rmse",
        labelCol="rating",
        predictionCol="prediction"
    )

    rmse = evaluator.evaluate(predictions)
    print(f"\nRMSE = {rmse}")

    return rmse


def show_predictions(predictions):
    print("\n+------+-------+------+----------+")
    print("|userId|movieId|rating|prediction|")
    print("+------+-------+------+----------+")
    predictions.select("userId", "movieId", "rating", "prediction").show(10)


def generate_recommendations(model):
    user_recs = model.recommendForAllUsers(5)

    print("\n+------+---------------------------------------------------------------------------------------------+")
    print("|userId|recommendations                                                                              |")
    print("+------+---------------------------------------------------------------------------------------------+")
    user_recs.show(5, truncate=False)

    return user_recs


def run_surprise_algorithms():
    data = Dataset.load_builtin("ml-100k")

    algorithms = {
        "SVD": SVD(),
        "NMF": NMF(),
        "kNN": KNNBasic()
    }

    results = {}

    for name, algo in algorithms.items():
        print(f"\n{name}")
        cv_results = cross_validate(
            algo,
            data,
            measures=["RMSE", "MAE"],
            cv=5,
            verbose=True
        )
        results[name] = cv_results

    return results


def main():
    spark = SparkSession.builder \
        .appName("MovieLens ALS") \
        .getOrCreate()

    spark.sparkContext.setLogLevel("ERROR")

    print("=" * 60)
    print("MOVIELENS 100K - ALS RECOMMENDATION SYSTEM")
    print("=" * 60)

    ratings = load_data(spark)

    print("\n" + "=" * 60)
    print("TRAINING ALS MODEL")
    print("=" * 60)
    model, predictions, test = train_als_model(ratings)

    print("\n" + "=" * 60)
    print("EVALUATION")
    print("=" * 60)
    rmse = evaluate_model(predictions)

    show_predictions(predictions)

    print("\n" + "=" * 60)
    print("RECOMMENDATIONS")
    print("=" * 60)
    user_recs = generate_recommendations(model)

    print("\n" + "=" * 60)
    print("SURPRISE LIBRARY COMPARISON")
    print("=" * 60)
    surprise_results = run_surprise_algorithms()

    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE")
    print("=" * 60)

    spark.stop()


if __name__ == "__main__":
    main()