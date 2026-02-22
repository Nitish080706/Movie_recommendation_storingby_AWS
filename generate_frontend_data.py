"""
Generate Frontend Data
=======================
Reads the ML outputs (clusters, labels, movies) and generates
a single JSON file that the frontend can load to display real
recommendation data instead of demo data.

Output:
  js/data.js  -- JavaScript file with real movie/cluster data
"""

import json
import os
import pandas as pd
import pyarrow.parquet as pq

# ============================================
#  Config
# ============================================
OUTPUT_DIR = "output"
MOVIES_CSV = "ml-latest-small/movies.csv"
LINKS_CSV = "ml-latest-small/links.csv"
CLUSTER_LABELS = f"{OUTPUT_DIR}/cluster_labels.json"
CLUSTER_PARQUET = f"{OUTPUT_DIR}/movie_clusters_labeled.parquet"
RECS_PARQUET = f"{OUTPUT_DIR}/recommendations.parquet"

print("=" * 55)
print("  Generate Frontend Data")
print("=" * 55)

# ============================================
#  Load Data
# ============================================
print("\n[LOAD] Loading movie metadata...")
movies_df = pd.read_csv(MOVIES_CSV)
print(f"   [OK] {len(movies_df):,} movies")

print("[LOAD] Loading links (for TMDB IDs)...")
links_df = pd.read_csv(LINKS_CSV)
print(f"   [OK] {len(links_df):,} links")

print("[LOAD] Loading cluster labels...")
with open(CLUSTER_LABELS, "r", encoding="utf-8") as f:
    cluster_labels = json.load(f)
print(f"   [OK] {len(cluster_labels)} cluster labels")

print("[LOAD] Loading clustered movie data...")
clusters_df = pq.read_table(CLUSTER_PARQUET).to_pandas()
print(f"   [OK] {len(clusters_df):,} clustered movies")

print("[LOAD] Loading recommendations...")
recs_df = pq.read_table(RECS_PARQUET).to_pandas()
print(f"   [OK] {len(recs_df):,} recommendation rows")

# ============================================
#  Merge TMDB IDs
# ============================================
print("\n[MERGE] Merging TMDB IDs for poster URLs...")
clusters_df = clusters_df.merge(links_df[["movieId", "tmdbId"]], on="movieId", how="left")

# ============================================
#  Build Movie Data
# ============================================
print("[BUILD] Building movie data for frontend...")

# Extract year from title (e.g., "Toy Story (1995)" -> 1995)
def extract_year(title):
    if pd.isna(title):
        return None
    import re
    match = re.search(r'\((\d{4})\)', str(title))
    return int(match.group(1)) if match else None

def extract_primary_genre(genres):
    if pd.isna(genres):
        return "Unknown"
    return str(genres).split("|")[0]

# Pick top-rated movies per cluster to feature on the frontend
# We'll pick movies that have TMDB IDs (so we can show posters)
featured_movies = []
movies_per_cluster = 8  # Show 8 movies per cluster

for cluster_id in sorted(cluster_labels.keys(), key=int):
    cid = int(cluster_id)
    cluster_movies = clusters_df[clusters_df["cluster"] == cid].copy()
    
    # Prefer movies with TMDB IDs
    with_tmdb = cluster_movies[cluster_movies["tmdbId"].notna()]
    if len(with_tmdb) > 0:
        sample = with_tmdb.head(movies_per_cluster)
    else:
        sample = cluster_movies.head(movies_per_cluster)
    
    for _, row in sample.iterrows():
        tmdb_id = int(row["tmdbId"]) if pd.notna(row["tmdbId"]) else None
        title_clean = str(row["title"]).split("(")[0].strip() if pd.notna(row["title"]) else "Movie"
        # Use a placeholder with movie title since we don't have TMDB poster paths
        poster = f"https://placehold.co/300x450/1a1a2e/e94560?text={title_clean.replace(' ', '+')[:20]}" if not tmdb_id else None
        featured_movies.append({
            "id": int(row["movieId"]),
            "title": row["title"] if pd.notna(row["title"]) else f"Movie {row['movieId']}",
            "year": extract_year(row["title"]),
            "genre": extract_primary_genre(row["genres"]),
            "genres": row["genres"] if pd.notna(row["genres"]) else "",
            "cluster": cid,
            "poster": poster,
            "tmdbId": tmdb_id
        })

print(f"   [OK] {len(featured_movies)} featured movies selected")

# ============================================
#  Build Cluster Data
# ============================================
print("[BUILD] Building cluster data...")

# Generate nice colors for clusters
cluster_colors = [
    "#e94560", "#6c5ce7", "#00b894", "#fdcb6e", "#74b9ff",
    "#e17055", "#a29bfe", "#55efc4", "#ff7675", "#fd79a8",
    "#636e72", "#00cec9", "#fab1a0", "#81ecec", "#dfe6e9",
    "#ffeaa7", "#d63031", "#0984e3", "#6c5ce7", "#e84393",
    "#2d3436", "#00b894", "#e17055", "#fdcb6e", "#74b9ff",
    "#a29bfe", "#55efc4", "#ff7675", "#fd79a8", "#636e72",
    "#00cec9", "#fab1a0", "#81ecec", "#dfe6e9", "#ffeaa7",
    "#d63031", "#0984e3", "#6c5ce7", "#e84393", "#2d3436"
]

cluster_emojis = [
    "🎬", "🎭", "💥", "🔍", "✨", "🧠", "🎪", "⚡", "🌟", "🎯",
    "🎸", "🌍", "🎮", "🔥", "💎", "🎵", "🏆", "🎨", "👻", "🚀",
    "🎩", "💫", "🎲", "🌊", "🎻", "🗡️", "🎁", "🌙", "🎪", "⭐",
    "🎤", "🏰", "🎹", "🌈", "👑", "🎶", "🎳", "🧩", "🎺", "💀"
]

clusters_data = []
for cid_str in sorted(cluster_labels.keys(), key=int):
    cid = int(cid_str)
    info = cluster_labels[cid_str]
    cluster_size = int(clusters_df[clusters_df["cluster"] == cid].shape[0])
    
    clusters_data.append({
        "id": cid,
        "label": f"{cluster_emojis[cid % len(cluster_emojis)]} {info['label']}",
        "description": info["description"],
        "color": cluster_colors[cid % len(cluster_colors)],
        "size": cluster_size
    })

print(f"   [OK] {len(clusters_data)} clusters built")

# ============================================
#  Build Recommendation Data (for sample users)
# ============================================
print("[BUILD] Building recommendation data...")

# Get top recommended movies per user (sample)
sample_user_ids = recs_df["userId"].unique()[:50]  # First 50 users
user_recs = {}

for uid in sample_user_ids:
    user_movies = recs_df[recs_df["userId"] == uid].sort_values("score", ascending=False)
    user_recs[int(uid)] = [int(mid) for mid in user_movies["movieId"].tolist()]

print(f"   [OK] Recommendations for {len(user_recs)} sample users")

# ============================================
#  Write Frontend Data File
# ============================================
print("\n[SAVE] Writing js/data.js...")

output = {
    "movies": featured_movies,
    "clusters": clusters_data,
    "userRecommendations": user_recs
}

# Write as a JS module that sets global variables
js_content = f"""// ============================================
//  REAL DATA — Generated from ML Pipeline
//  Generated at: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
//  Movies: {len(featured_movies)} | Clusters: {len(clusters_data)}
// ============================================

const REAL_MOVIES = {json.dumps(featured_movies, indent=2, ensure_ascii=False)};

const REAL_CLUSTERS = {json.dumps(clusters_data, indent=2, ensure_ascii=False)};

const USER_RECOMMENDATIONS = {json.dumps(user_recs, ensure_ascii=False)};

// Flag to signal real data is available
const REAL_DATA_LOADED = true;
"""

os.makedirs("js", exist_ok=True)
with open("js/data.js", "w", encoding="utf-8") as f:
    f.write(js_content)

print(f"   [OK] js/data.js saved ({len(js_content):,} bytes)")

# ============================================
#  Summary
# ============================================
print("\n" + "=" * 55)
print("  [OK] FRONTEND DATA GENERATED!")
print("=" * 55)
print(f"""
   Featured Movies:  {len(featured_movies)}
   Clusters:         {len(clusters_data)}
   Sample Users:     {len(user_recs)}
   Output:           js/data.js

   Next: Update the frontend HTML/JS to use REAL_MOVIES
         and REAL_CLUSTERS instead of DEMO data.
""")
