# 🎬 CineAI — AI-Powered Movie Recommendation System

An intelligent movie recommendation platform that combines **Collaborative Filtering (ALS)**, **K-Means Clustering**, and **Generative AI** to deliver personalized movie recommendations with human-readable explanations.

![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python)
![PySpark](https://img.shields.io/badge/PySpark-3.5-orange?logo=apache-spark)
![AWS](https://img.shields.io/badge/AWS-S3%20%7C%20Lambda%20%7C%20API%20Gateway-yellow?logo=amazon-aws)
![HTML](https://img.shields.io/badge/Frontend-HTML%20%7C%20CSS%20%7C%20JS-green?logo=html5)

---

## 📋 Table of Contents

- [Features](#-features)
- [Architecture](#-architecture)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Setup & Installation](#-setup--installation)
- [Pipeline Execution](#-pipeline-execution)
- [How It Works](#-how-it-works)
- [Frontend Pages](#-frontend-pages)
- [API Endpoints](#-api-endpoints)
- [Screenshots](#-screenshots)

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🤖 **ALS Collaborative Filtering** | Trains on user-movie ratings to learn latent preferences (50-dim embeddings) |
| 🎯 **K-Means Clustering** | Groups 8,954 movies into 40 thematic clusters based on embedding similarity |
| 🏷️ **GenAI Cluster Labels** | Uses Llama 3.3 70B (via Groq) to generate human-readable cluster names |
| 🖥️ **Glassmorphism UI** | Premium dark-themed frontend with animations, search, and interactive elements |
| 📡 **Event Tracking** | Captures clicks, watches, ratings, searches, and watchlist actions |
| 🔐 **JWT Authentication** | Secure login/signup with token-based auth |
| ☁️ **AWS Integration** | S3 for data storage, API Gateway + Lambda for REST API |

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                        FRONTEND                              │
│  index.html → home.html → movie.html → taste-profile.html   │
│  (Login)      (Browse)    (Details)    (User Profile)        │
│       ↕            ↕           ↕             ↕               │
│              js/api.js (HTTP Client)                         │
│              js/data.js (ML Data — 320 movies, 40 clusters)  │
│              js/config.js (Configuration)                    │
│              js/auth.js (JWT Auth)                           │
└────────────────────────┬─────────────────────────────────────┘
                         │
                    REST API Calls
                         │
┌────────────────────────▼─────────────────────────────────────┐
│                    AWS BACKEND                                │
│  ┌──────────────┐  ┌──────────┐  ┌────────────────────────┐ │
│  │ API Gateway   │→│  Lambda   │→│  DynamoDB               │ │
│  │ (REST API)    │  │(Node.js) │  │  - users table          │ │
│  └──────────────┘  └──────────┘  │  - interactions table    │ │
│                                   └────────────────────────┘ │
│  ┌──────────────────────────────────────────────────────────┐│
│  │  S3 Bucket: nitish-ai-project-2026                       ││
│  │  └── output/                                             ││
│  │      ├── movie_embeddings.parquet (2.5 MB)               ││
│  │      ├── user_embeddings.parquet (216 KB)                ││
│  │      ├── movie_clusters_labeled.parquet (2.7 MB)         ││
│  │      ├── cluster_labels.json (7 KB)                      ││
│  │      ├── recommendations.parquet (54 KB)                 ││
│  │      └── recommendations/ (610 JSON files)               ││
│  └──────────────────────────────────────────────────────────┘│
└──────────────────────────────────────────────────────────────┘
                         │
                  Offline ML Pipeline
                         │
┌────────────────────────▼─────────────────────────────────────┐
│                   ML PIPELINE                                 │
│                                                               │
│  1. train_recommender.py                                      │
│     └── PySpark ALS → user & movie embeddings                │
│                                                               │
│  2. cluster_movies.py                                         │
│     └── scikit-learn KMeans → 40 movie clusters              │
│                                                               │
│  3. label_clusters.py                                         │
│     └── Groq/Gemini/OpenAI → human-readable cluster labels   │
│                                                               │
│  4. generate_frontend_data.py                                 │
│     └── Merge all outputs → js/data.js for frontend          │
└──────────────────────────────────────────────────────────────┘
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| **ML Model** | PySpark ALS (Alternating Least Squares) |
| **Clustering** | scikit-learn KMeans + Silhouette Analysis |
| **GenAI Labeling** | Groq (Llama 3.3 70B) / Gemini / OpenAI |
| **Frontend** | HTML5, CSS3, Vanilla JavaScript |
| **Design** | Glassmorphism, CSS animations, dark theme |
| **Backend** | AWS API Gateway + Lambda (Node.js) |
| **Database** | AWS DynamoDB |
| **Storage** | AWS S3 |
| **Data Format** | Apache Parquet, JSON |
| **Dataset** | MovieLens Latest Small (100K ratings, 9,742 movies) |

---

## 📂 Project Structure

```
Mini Project/
├── index.html                    # Login / Signup page
├── home.html                     # Home — recommendations & clusters
├── movie.html                    # Movie detail — ratings & AI explanation
├── taste-profile.html            # User taste profile & cluster affinity
├── admin.html                    # Admin dashboard
│
├── css/
│   └── style.css                 # Design system (glassmorphism, animations)
│
├── js/
│   ├── config.js                 # Configuration & data source helpers
│   ├── data.js                   # Generated ML data (320 movies, 40 clusters)
│   ├── auth.js                   # JWT authentication module
│   └── api.js                    # HTTP client & data handlers
│
├── train_recommender.py          # Step 1: ALS model training
├── cluster_movies.py             # Step 2: KMeans clustering
├── label_clusters.py             # Step 3: GenAI cluster labeling
├── generate_frontend_data.py     # Step 4: Generate frontend data
│
├── requirements.txt              # Python dependencies
├── .env                          # API keys (not committed)
├── .gitignore                    # Git ignore rules
└── README.md                     # This file
```

---

## 🚀 Setup & Installation

### Prerequisites

- Python 3.11+
- Java 17+ (for PySpark)
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/cineai-movie-recommendation.git
cd cineai-movie-recommendation
```

### 2. Create Virtual Environment

```bash
python -m venv .venv

# Windows
.\.venv\Scripts\Activate.ps1

# macOS/Linux
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Set Up Environment Variables

Create a `.env` file in the project root:

```env
# AWS
S3_BUCKET=your-s3-bucket-name

# GenAI Provider (set ONE of these)
GROQ_API_KEY=your-groq-api-key
GEMINI_API_KEY=your-gemini-api-key
OPENAI_API_KEY=your-openai-api-key

# Backend
JWT_SECRET=your-jwt-secret
invoke_url=https://your-api-gateway-url.amazonaws.com/prod
```

### 5. Download Dataset

Download [MovieLens Latest Small](https://grouplens.org/datasets/movielens/latest/) and extract to `ml-latest-small/`.

---

## ⚙️ Pipeline Execution

Run the ML pipeline in order:

```bash
# Step 1: Train ALS model (≈2 minutes)
python train_recommender.py

# Step 2: Cluster movie embeddings (≈30 seconds)
python cluster_movies.py

# Step 3: Label clusters with GenAI (≈30 seconds)
python label_clusters.py

# Step 4: Generate frontend data
python generate_frontend_data.py
```

### Upload to S3 (optional)

```bash
aws s3 sync output/ s3://your-bucket/output/ --delete
```

---

## 🧠 How It Works

### 1. ALS Collaborative Filtering

The ALS (Alternating Least Squares) algorithm factorizes the sparse user-movie rating matrix into two low-rank matrices:

```
Ratings Matrix (610 × 9,742)  ≈  Users (610 × 50)  ×  Movies (50 × 9,742)
```

Each user and movie gets a **50-dimensional embedding vector**. The predicted rating is the dot product of user and movie embeddings.

**Model Performance:** RMSE = 0.8723 on test set

### 2. K-Means Clustering

Movie embeddings are clustered using K-Means with automatic k-tuning:

- **Feature preprocessing:** StandardScaler normalization
- **K selection:** Silhouette score analysis (k=10 to k=50)
- **Optimal k:** 40 clusters (silhouette score: 0.044)
- **Result:** 8,954 movies grouped into 40 thematic clusters

### 3. GenAI Cluster Labeling

Each cluster is sent to a large language model with:
- Cluster size and top genres
- Sample movie titles

The LLM generates a **human-readable label** and **description** for each cluster.

**Examples:**
| Cluster | Label | Description |
|---------|-------|-------------|
| 0 | High Octane Action | High-energy action films with adventure and drama |
| 5 | Timeless Classic Films | Beloved classics spanning multiple decades |
| 12 | Animated Family Fun | Family-friendly animated features |
| 23 | Mind-Bending Sci-Fi | Thought-provoking science fiction narratives |

---

## 🖥️ Frontend Pages

| Page | Description |
|------|-------------|
| **Login/Signup** (`index.html`) | Glassmorphism auth card with demo mode |
| **Home** (`home.html`) | Hero banner, personalized recommendations, 40 cluster sections, search |
| **Movie Detail** (`movie.html`) | Poster, metadata, AI explanation, star ratings, similar movies |
| **Taste Profile** (`taste-profile.html`) | Genre radar chart, AI taste summary, cluster affinity cards |
| **Admin Dashboard** (`admin.html`) | System metrics, model stats, pipeline monitoring |

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/signup` | Create new user account |
| `POST` | `/login` | Authenticate & receive JWT |
| `GET` | `/recommendations?user_id=` | Get personalized movie recommendations |
| `POST` | `/interact` | Log user interaction (click, watch, rate) |
| `GET` | `/taste-profile?user_id=` | Get user's taste profile & cluster affinity |
| `GET` | `/explain?user_id=&movie_id=` | Get AI explanation for a recommendation |

---

## 📊 Model Metrics

| Metric | Value |
|--------|-------|
| Training RMSE | 0.8723 |
| Total Movies | 9,742 |
| Clustered Movies | 8,954 |
| Number of Clusters | 40 |
| Silhouette Score | 0.044 |
| Embedding Dimensions | 50 |
| Users in Dataset | 610 |
| Total Ratings | 100,836 |

---

## 🙏 Credits

- **Dataset:** [MovieLens](https://grouplens.org/datasets/movielens/) by GroupLens Research
- **ML Framework:** [Apache Spark MLlib](https://spark.apache.org/mllib/)
- **GenAI:** [Groq](https://groq.com/) (Llama 3.3 70B)
- **Design Inspiration:** Netflix, Disney+, Spotify

---

## 📄 License

This project is built for academic/educational purposes as a Mini Project.

---

<p align="center">
  Built with ❤️ using PySpark + KMeans + GenAI + HTML/CSS/JS
</p>
