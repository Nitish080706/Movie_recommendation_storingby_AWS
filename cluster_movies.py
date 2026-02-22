"""
Movie Embedding Clustering
===========================
Clusters movie embeddings (from ALS) using K-Means, then merges with
movie metadata so each movie gets a cluster label.

Outputs:
  output/movie_clusters.parquet   – movieId, title, genres, cluster, embedding
  output/cluster_summary.json    – per-cluster stats (size, top genres, sample titles)
"""

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import json
import os

# ============================================
#  Config
# ============================================
EMBEDDINGS_PATH = "output/movie_embeddings.parquet"
MOVIES_CSV = "ml-latest-small/movies.csv"          # Switch to ml-32m for full dataset
OUTPUT_DIR = "output"
N_CLUSTERS = 20                                     # Number of clusters (tune as needed)
RANDOM_STATE = 42

print("=" * 55)
print("  Movie Embedding Clustering")
print("=" * 55)

# ============================================
#  Load Data
# ============================================
print(f"\n[LOAD] Loading movie embeddings from: {EMBEDDINGS_PATH}")
emb_df = pq.read_table(EMBEDDINGS_PATH).to_pandas()
print(f"   [OK] {len(emb_df):,} movie embeddings loaded (dim={len(emb_df['features'].iloc[0])})")

print(f"[LOAD] Loading movie metadata from: {MOVIES_CSV}")
movies_df = pd.read_csv(MOVIES_CSV)
print(f"   [OK] {len(movies_df):,} movies loaded")

# ============================================
#  Prepare Feature Matrix
# ============================================
print("\n[PREP] Building feature matrix...")

# Convert list-of-floats column to a 2D numpy array
X = np.array(emb_df["features"].tolist())

# Standardize features (important for K-Means)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(f"   [OK] Feature matrix shape: {X_scaled.shape}")

# ============================================
#  Find Optimal K (Elbow + Silhouette)
# ============================================
print("\n[TUNE] Evaluating cluster counts (silhouette score)...")

k_range = [10, 15, 20, 25, 30, 40]
best_k = N_CLUSTERS
best_score = -1

for k in k_range:
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10, max_iter=300)
    labels = km.fit_predict(X_scaled)
    score = silhouette_score(X_scaled, labels, sample_size=min(5000, len(X_scaled)))
    marker = ""
    if score > best_score:
        best_score = score
        best_k = k
        marker = "  <-- best so far"
    print(f"   k={k:3d}  silhouette={score:.4f}{marker}")

print(f"\n   [OK] Best k={best_k} (silhouette={best_score:.4f})")

# ============================================
#  Final Clustering with Best K
# ============================================
print(f"\n[CLUSTER] Running K-Means with k={best_k}...")
kmeans = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=10, max_iter=300)
emb_df["cluster"] = kmeans.fit_predict(X_scaled)
print(f"   [OK] Clustering complete")

# ============================================
#  Merge with Movie Metadata
# ============================================
print("\n[MERGE] Joining clusters with movie metadata...")
merged = emb_df.rename(columns={"id": "movieId"}).merge(movies_df, on="movieId", how="left")

# Reorder columns for clarity
merged = merged[["movieId", "title", "genres", "cluster", "features"]]
print(f"   [OK] {len(merged):,} movies with cluster assignments")

# Show cluster distribution
print("\n   Cluster distribution:")
dist = merged["cluster"].value_counts().sort_index()
for cluster_id, count in dist.items():
    bar = "#" * max(1, count // 20)
    print(f"     Cluster {cluster_id:2d}: {count:5d} movies {bar}")

# ============================================
#  Save Clustered Data
# ============================================
print(f"\n[SAVE] Saving clustered data to {OUTPUT_DIR}/")

# Save full clustered data as Parquet
pq.write_table(
    pa.Table.from_pandas(merged),
    f"{OUTPUT_DIR}/movie_clusters.parquet"
)
print(f"   [OK] movie_clusters.parquet saved")

# ============================================
#  Generate Cluster Summary
# ============================================
print("\n[SUMMARY] Generating cluster summary...")

cluster_summary = {}
for cluster_id in sorted(merged["cluster"].unique()):
    cluster_movies = merged[merged["cluster"] == cluster_id]

    # Top genres in this cluster
    all_genres = cluster_movies["genres"].dropna().str.split("|").explode()
    top_genres = all_genres.value_counts().head(5).to_dict()

    # Sample movie titles
    sample_titles = cluster_movies["title"].dropna().head(10).tolist()

    cluster_summary[int(cluster_id)] = {
        "size": int(len(cluster_movies)),
        "top_genres": top_genres,
        "sample_titles": sample_titles,
    }

with open(f"{OUTPUT_DIR}/cluster_summary.json", "w", encoding="utf-8") as f:
    json.dump(cluster_summary, f, indent=2, ensure_ascii=False)
print(f"   [OK] cluster_summary.json saved")

# ============================================
#  Print Summary
# ============================================
print("\n" + "=" * 55)
print("  [OK] CLUSTERING COMPLETE!")
print("=" * 55)
print(f"""
   Embeddings:     {EMBEDDINGS_PATH}
   Movies:         {MOVIES_CSV}
   Clusters (k):   {best_k}
   Silhouette:     {best_score:.4f}
   Outputs in:     {OUTPUT_DIR}/
      movie_clusters.parquet
      cluster_summary.json

   Next step:
   1. Review cluster_summary.json
   2. Use GenAI to label clusters with human-readable names
   3. Upload to S3 for the recommendation API
""")
