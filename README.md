# Movie Recommendation System

A simple content-based movie recommender built with Python, Streamlit, Pandas, and Scikit-learn.

## Features
- Select a movie from a small demo catalogue
- Recommend movies with similar genres
- Show genre, illustrative rating, and similarity score
- Adjust the number of recommendations

## Technique
This project uses **content-based filtering**:
1. Movie genres are treated as text features.
2. TF-IDF converts genre descriptions into numeric vectors.
3. Cosine similarity measures how similar two genre vectors are.
4. The app ranks movies by similarity and excludes the selected movie.

The demo rating is shown as additional context; it is not used to calculate similarity.

## Setup
```bash
python -m venv .venv
```

Activate the environment:

**Windows**
```bash
.venv\\Scripts\\activate
```

**macOS/Linux**
```bash
source .venv/bin/activate
```

Install packages:
```bash
pip install -r requirements.txt
```

Run:
```bash
streamlit run app.py
```

Open the local URL shown in the terminal (usually http://localhost:8501).

## Dataset
The app currently includes 20 illustrative movie records directly in `app.py` so it can run immediately. Ratings are sample values and should not be represented as current IMDb ratings.

## How to improve
- Replace the demo list with MovieLens `movies.csv` and `ratings.csv`.
- Build collaborative filtering from user-item ratings.
- Add user login and collect user ratings.
- Evaluate recommendations with Precision@K, Recall@K, and RMSE (for rating prediction).
- Add filters by genre and minimum rating.
