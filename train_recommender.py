from pyspark.sql import SparkSession
from pyspark.ml.recommendation import ALS
from pyspark.ml.evaluation import RegressionEvaluator
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import json
import os

# ============================================
#  Windows / Encoding Fixes (must be first)
# ============================================
os.environ['PYTHONIOENCODING'] = 'utf-8'

# Use Python 3.11 for Spark workers
PYTHON311 = r"C:\Users\msnrn\AppData\Local\Programs\Python\Python311\python.exe"
os.environ['PYSPARK_PYTHON'] = PYTHON311
os.environ['PYSPARK_DRIVER_PYTHON'] = PYTHON311

# ============================================
#  Config
# ============================================
DATASET_PATH = "ml-latest-small/ratings.csv"   # Switch to ml-32m/ratings.csv for full dataset
OUTPUT_DIR = "output"
TOP_K = 10
ALS_RANK = 50
ALS_MAX_ITER = 15
ALS_REG_PARAM = 0.1
SAMPLE_SIZE = 1000

# ============================================
#  Start Spark
# ============================================
spark = SparkSession.builder \
    .appName("MovieRecommender") \
    .config("spark.driver.memory", "4g") \
    .config("spark.driver.host", "127.0.0.1") \
    .config("spark.driver.bindAddress", "127.0.0.1") \
    .config("spark.driver.extraJavaOptions", "-Xss64m") \
    .config("spark.executor.extraJavaOptions", "-Xss64m") \
    .config("spark.sql.shuffle.partitions", "200") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

print("=" * 50)
print("  Movie Recommendation System -- Training")
print("=" * 50)

# ============================================
#  Load Ratings
# ============================================
print(f"\n[LOAD] Loading ratings from: {DATASET_PATH}")
ratings = spark.read.csv(DATASET_PATH, header=True, inferSchema=True)

if "timestamp" in ratings.columns:
    ratings = ratings.drop("timestamp")

total_ratings = ratings.count()
total_users = ratings.select("userId").distinct().count()
total_movies = ratings.select("movieId").distinct().count()
print(f"   [OK] {total_ratings:,} ratings | {total_users:,} users | {total_movies:,} movies")

# ============================================
#  Train/Test Split
# ============================================
print("\n[SPLIT] Splitting data: 80% train / 20% test")
(training, test) = ratings.randomSplit([0.8, 0.2], seed=42)
print(f"   Train: {training.count():,} | Test: {test.count():,}")

# ============================================
#  Train ALS Model
# ============================================
print(f"\n[TRAIN] Training ALS model (rank={ALS_RANK}, maxIter={ALS_MAX_ITER}, regParam={ALS_REG_PARAM})")

als = ALS(
    rank=ALS_RANK,
    maxIter=ALS_MAX_ITER,
    regParam=ALS_REG_PARAM,
    userCol="userId",
    itemCol="movieId",
    ratingCol="rating",
    coldStartStrategy="drop",
    nonnegative=True
)

model = als.fit(training)
print("   [OK] Model trained successfully")

# ============================================
#  Evaluate Model
# ============================================
print("\n[EVAL] Evaluating model on test set...")
predictions = model.transform(test)
evaluator = RegressionEvaluator(
    metricName="rmse",
    labelCol="rating",
    predictionCol="prediction"
)
rmse = evaluator.evaluate(predictions)
print(f"   [OK] RMSE = {rmse:.4f}  (lower is better, target < 1.0)")

# ============================================
#  Save Embeddings via Pandas (bypasses winutils)
# ============================================
print(f"\n[SAVE] Saving embeddings to {OUTPUT_DIR}/")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Collect to Pandas and save with PyArrow -- no Hadoop/winutils needed
print("   Collecting user embeddings...")
user_df = model.userFactors.toPandas()
pq.write_table(pa.Table.from_pandas(user_df), f"{OUTPUT_DIR}/user_embeddings.parquet")
print(f"   [OK] User embeddings saved ({len(user_df)} users)")

print("   Collecting movie embeddings...")
item_df = model.itemFactors.toPandas()
pq.write_table(pa.Table.from_pandas(item_df), f"{OUTPUT_DIR}/movie_embeddings.parquet")
print(f"   [OK] Movie embeddings saved ({len(item_df)} movies)")

# ============================================
#  Generate Top-K Recommendations
# ============================================
print(f"\n[RECS] Generating top {TOP_K} recommendations per user...")
userRecs = model.recommendForAllUsers(TOP_K)

# Collect to Pandas and flatten for clean Parquet storage
print("   Collecting recommendations (this may take a moment)...")
recs_df = userRecs.toPandas()

rows = []
for _, row in recs_df.iterrows():
    for rec in row["recommendations"]:
        rows.append({
            "userId": row["userId"],
            "movieId": rec.movieId,
            "score": round(float(rec.rating), 4)
        })

flat_recs_df = pd.DataFrame(rows)
pq.write_table(pa.Table.from_pandas(flat_recs_df), f"{OUTPUT_DIR}/recommendations.parquet")
print(f"   [OK] Recommendations saved as Parquet ({len(flat_recs_df):,} rows)")

# ============================================
#  Save per-user JSON files (sample)
# ============================================
print(f"\n[JSON] Saving per-user JSON for up to {SAMPLE_SIZE} users...")
os.makedirs(f"{OUTPUT_DIR}/recommendations", exist_ok=True)

sample_df = recs_df.head(SAMPLE_SIZE)
for _, row in sample_df.iterrows():
    user_id = row["userId"]
    rec_list = [
        {"movieId": rec.movieId, "rating": round(float(rec.rating), 3)}
        for rec in row["recommendations"]
    ]
    with open(f"{OUTPUT_DIR}/recommendations/{user_id}.json", "w") as f:
        json.dump(rec_list, f)

print(f"   [OK] {len(sample_df)} user JSON files written")

# ============================================
#  Summary
# ============================================
print("\n" + "=" * 50)
print("  [OK] TRAINING COMPLETE!")
print("=" * 50)
print(f"""
   Dataset:       {DATASET_PATH}
   ALS Rank:      {ALS_RANK}
   RMSE:          {rmse:.4f}
   Outputs in:    {OUTPUT_DIR}/
      user_embeddings.parquet
      movie_embeddings.parquet
      recommendations.parquet
      recommendations/  (per-user JSONs)

   Next steps:
   1. Upload {OUTPUT_DIR}/ to s3://nitish-ai-project-2026/
   2. Run clustering script on movie_embeddings.parquet
   3. Use GenAI to label clusters
""")

spark.stop()