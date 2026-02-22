"""
GenAI Cluster Labeling
=======================
Reads cluster_summary.json and uses a GenAI model to generate
human-readable labels for each movie cluster.

Supports multiple providers (set ONE in your .env):
  GROQ_API_KEY=...         (Groq -- fast & free, uses Llama 3.3 70B)
  GEMINI_API_KEY=...       (Google Gemini -- free tier available)
  OPENAI_API_KEY=...       (OpenAI GPT-4o-mini)

Outputs:
  output/cluster_labels.json   -- {cluster_id: {label, description}}
  output/movie_clusters_labeled.parquet -- full data with labels merged in
"""

import json
import os
import time
import re
import sys

# ============================================
#  Config
# ============================================
CLUSTER_SUMMARY_PATH = "output/cluster_summary.json"
CLUSTERS_PARQUET_PATH = "output/movie_clusters.parquet"
OUTPUT_DIR = "output"

# Load .env manually (avoid extra dependency)
if os.path.exists(".env"):
    with open(".env", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, val = line.split("=", 1)
                os.environ.setdefault(key.strip(), val.strip())

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")

print("=" * 55)
print("  GenAI Cluster Labeling")
print("=" * 55)

# ============================================
#  Detect Provider
# ============================================
PROVIDER = None
if GROQ_API_KEY:
    PROVIDER = "groq"
    print(f"\n[PROVIDER] Using Groq (Llama 3.3 70B)")
elif GEMINI_API_KEY:
    PROVIDER = "gemini"
    print(f"\n[PROVIDER] Using Google Gemini")
elif OPENAI_API_KEY:
    PROVIDER = "openai"
    print(f"\n[PROVIDER] Using OpenAI")
else:
    print("\n[ERROR] No API key found!")
    print("   Set one of these in your .env file:")
    print("     GROQ_API_KEY=your-key-here")
    print("     GEMINI_API_KEY=your-key-here")
    print("     OPENAI_API_KEY=your-key-here")
    sys.exit(1)

# ============================================
#  Load Cluster Summary
# ============================================
print(f"\n[LOAD] Loading cluster summary from: {CLUSTER_SUMMARY_PATH}")
with open(CLUSTER_SUMMARY_PATH, "r", encoding="utf-8") as f:
    cluster_summary = json.load(f)
print(f"   [OK] {len(cluster_summary)} clusters loaded")

# ============================================
#  Build Prompt
# ============================================
def build_prompt(cluster_data: dict) -> str:
    """Build a prompt that asks the LLM to label all clusters at once."""
    cluster_descriptions = []
    for cluster_id in sorted(cluster_data.keys(), key=int):
        info = cluster_data[cluster_id]
        genres = ", ".join(f"{g} ({c})" for g, c in info["top_genres"].items())
        titles = ", ".join(info["sample_titles"][:8])
        cluster_descriptions.append(
            f"Cluster {cluster_id} ({info['size']} movies):\n"
            f"  Top genres: {genres}\n"
            f"  Sample titles: {titles}"
        )

    clusters_text = "\n\n".join(cluster_descriptions)

    return f"""You are a movie expert. I have clustered {len(cluster_data)} groups of movies 
based on their collaborative filtering embeddings (what users who liked these movies also liked).

For each cluster below, provide:
1. A short, catchy label (3-6 words) that captures the cluster's theme
2. A one-sentence description explaining what ties these movies together

Here are the clusters:

{clusters_text}

Respond in valid JSON format ONLY, with no extra text. Use this exact structure:
{{
  "0": {{"label": "Classic Action Adventures", "description": "High-octane action films from the 80s and 90s..."}},
  "1": {{"label": "...", "description": "..."}},
  ...
}}

Important:
- Labels should be specific and evocative, NOT generic like "Drama Mix" or "Various Films"
- Consider the sample titles and genre distribution together
- The label should help a user understand what kind of movies they'll find
- Return ALL {len(cluster_data)} clusters in the JSON response"""


# ============================================
#  API Callers
# ============================================
def call_gemini(prompt: str, max_retries: int = 3) -> str:
    """Call Google Gemini API with retry logic for rate limits."""
    import urllib.request
    import urllib.error

    # Models to try in order (lower-quota models first)
    models_to_try = ["gemini-2.0-flash-lite", "gemini-2.0-flash"]

    for model in models_to_try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={GEMINI_API_KEY}"

        payload = json.dumps({
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.7,
                "maxOutputTokens": 8192,
                "responseMimeType": "application/json"
            }
        }).encode("utf-8")

        for attempt in range(max_retries):
            req = urllib.request.Request(
                url,
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST"
            )

            try:
                print(f"   Trying {model} (attempt {attempt + 1}/{max_retries})...")
                with urllib.request.urlopen(req, timeout=120) as resp:
                    result = json.loads(resp.read().decode("utf-8"))
                    return result["candidates"][0]["content"]["parts"][0]["text"]
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", errors="replace")
                if e.code == 429:
                    wait = 10 * (attempt + 1)  # 10s, 20s, 30s
                    print(f"   [RATE LIMIT] {model} -- waiting {wait}s before retry...")
                    time.sleep(wait)
                    if attempt == max_retries - 1:
                        print(f"   [SKIP] {model} quota exhausted, trying next model...")
                        break  # try next model
                elif e.code == 404:
                    print(f"   [SKIP] {model} not available, trying next model...")
                    break  # try next model
                else:
                    print(f"   [ERROR] Gemini API error {e.code}: {body[:500]}")
                    raise

    print("   [ERROR] All Gemini models exhausted. Please check your quota.")
    print("   Your free tier may have hit its daily limit.")
    print("   Options:")
    print("     1. Wait a minute and retry")
    print("     2. Add OPENAI_API_KEY to .env instead")
    print("     3. Enable billing on your Google AI Studio account")
    sys.exit(1)


def call_openai(prompt: str) -> str:
    """Call OpenAI API."""
    import urllib.request
    import urllib.error

    url = "https://api.openai.com/v1/chat/completions"

    payload = json.dumps({
        "model": "gpt-4o-mini",
        "messages": [
            {"role": "system", "content": "You are a movie expert. Respond only with valid JSON."},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.7,
        "max_tokens": 8192,
        "response_format": {"type": "json_object"}
    }).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {OPENAI_API_KEY}"
        },
        method="POST"
    )

    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            result = json.loads(resp.read().decode("utf-8"))
            return result["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        print(f"   [ERROR] OpenAI API error {e.code}: {body[:500]}")
        raise


def call_groq(prompt: str) -> str:
    """Call Groq API (OpenAI-compatible)."""
    import urllib.request
    import urllib.error

    url = "https://api.groq.com/openai/v1/chat/completions"

    payload = json.dumps({
        "model": "llama-3.3-70b-versatile",
        "messages": [
            {"role": "system", "content": "You are a movie expert. Respond only with valid JSON."},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.7,
        "max_tokens": 8192,
        "response_format": {"type": "json_object"}
    }).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "User-Agent": "movie-cluster-labeler/1.0"
        },
        method="POST"
    )

    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            result = json.loads(resp.read().decode("utf-8"))
            return result["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        print(f"   [ERROR] Groq API error {e.code}: {body[:500]}")
        raise


# ============================================
#  Call GenAI
# ============================================
print(f"\n[GENAI] Sending {len(cluster_summary)} clusters to {PROVIDER.upper()} for labeling...")
print("   (this may take 15-30 seconds)")

prompt = build_prompt(cluster_summary)

if PROVIDER == "groq":
    raw_response = call_groq(prompt)
elif PROVIDER == "gemini":
    raw_response = call_gemini(prompt)
elif PROVIDER == "openai":
    raw_response = call_openai(prompt)

# ============================================
#  Parse Response
# ============================================
print("\n[PARSE] Parsing GenAI response...")

# Try to extract JSON from the response (handle markdown code blocks)
json_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw_response, re.DOTALL)
if json_match:
    labels = json.loads(json_match.group(1))
else:
    labels = json.loads(raw_response)

# Validate all clusters are labeled
labeled_count = len(labels)
total_clusters = len(cluster_summary)
print(f"   [OK] {labeled_count}/{total_clusters} clusters labeled")

if labeled_count < total_clusters:
    missing = set(cluster_summary.keys()) - set(labels.keys())
    print(f"   [WARN] Missing labels for clusters: {missing}")
    for cid in missing:
        labels[cid] = {
            "label": f"Movie Group {cid}",
            "description": "Unlabeled cluster"
        }

# ============================================
#  Save Labels
# ============================================
print(f"\n[SAVE] Saving labels to {OUTPUT_DIR}/")

with open(f"{OUTPUT_DIR}/cluster_labels.json", "w", encoding="utf-8") as f:
    json.dump(labels, f, indent=2, ensure_ascii=False)
print(f"   [OK] cluster_labels.json saved")

# ============================================
#  Merge Labels into Parquet
# ============================================
print("\n[MERGE] Merging labels into movie_clusters.parquet...")

import pandas as pd
import pyarrow.parquet as pq
import pyarrow as pa

clusters_df = pq.read_table(CLUSTERS_PARQUET_PATH).to_pandas()

# Build a label lookup
label_map = {int(k): v["label"] for k, v in labels.items()}
desc_map = {int(k): v["description"] for k, v in labels.items()}

clusters_df["cluster_label"] = clusters_df["cluster"].map(label_map)
clusters_df["cluster_description"] = clusters_df["cluster"].map(desc_map)

# Save labeled version
pq.write_table(
    pa.Table.from_pandas(clusters_df),
    f"{OUTPUT_DIR}/movie_clusters_labeled.parquet"
)
print(f"   [OK] movie_clusters_labeled.parquet saved ({len(clusters_df):,} movies)")

# ============================================
#  Print Results
# ============================================
print("\n" + "=" * 55)
print("  [OK] CLUSTER LABELING COMPLETE!")
print("=" * 55)
print()

for cid in sorted(labels.keys(), key=int):
    info = labels[cid]
    size = cluster_summary.get(str(cid), {}).get("size", "?")
    print(f"  Cluster {int(cid):2d} ({size:>4} movies): {info['label']}")
    print(f"    {info['description']}")
    print()

print(f"""   Outputs in: {OUTPUT_DIR}/
      cluster_labels.json             -- labels + descriptions
      movie_clusters_labeled.parquet   -- full data with labels

   Next steps:
   1. Upload output/ to s3://{os.environ.get('S3_BUCKET', 'your-bucket')}/
   2. Connect labels to your frontend recommendation API
""")
