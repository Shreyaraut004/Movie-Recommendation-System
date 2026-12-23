import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Movie Recommender", page_icon="🎬")
st.title("🎬 Movie Recommendation System")
st.write("Choose a movie and discover similar movies using their genres.")

# Small demonstration dataset. Replace with a larger public dataset for a stronger model.
movies = pd.DataFrame([
    {"title":"The Dark Knight","genres":"Action Crime Drama","rating":9.0},
    {"title":"Batman Begins","genres":"Action Crime Drama","rating":8.2},
    {"title":"The Avengers","genres":"Action Adventure Sci-Fi","rating":8.0},
    {"title":"Iron Man","genres":"Action Adventure Sci-Fi","rating":7.9},
    {"title":"Interstellar","genres":"Adventure Drama Sci-Fi","rating":8.7},
    {"title":"The Martian","genres":"Adventure Drama Sci-Fi","rating":8.0},
    {"title":"Inception","genres":"Action Adventure Sci-Fi Thriller","rating":8.8},
    {"title":"The Matrix","genres":"Action Sci-Fi","rating":8.7},
    {"title":"Titanic","genres":"Drama Romance","rating":7.9},
    {"title":"La La Land","genres":"Drama Music Romance","rating":8.0},
    {"title":"The Notebook","genres":"Drama Romance","rating":7.8},
    {"title":"Finding Nemo","genres":"Animation Adventure Comedy Family","rating":8.2},
    {"title":"Toy Story","genres":"Animation Adventure Comedy Family","rating":8.3},
    {"title":"Coco","genres":"Animation Adventure Family Music","rating":8.4},
    {"title":"Joker","genres":"Crime Drama Thriller","rating":8.4},
    {"title":"Se7en","genres":"Crime Drama Mystery Thriller","rating":8.6},
    {"title":"The Conjuring","genres":"Horror Mystery Thriller","rating":7.5},
    {"title":"Get Out","genres":"Horror Mystery Thriller","rating":7.8},
    {"title":"Jurassic Park","genres":"Adventure Sci-Fi Thriller","rating":8.2},
    {"title":"Spider-Man: Into the Spider-Verse","genres":"Animation Action Adventure","rating":8.7},
])

# Convert genre text to numeric vectors and calculate cosine similarity.
vectorizer = TfidfVectorizer()
genre_matrix = vectorizer.fit_transform(movies["genres"])
similarity = cosine_similarity(genre_matrix)

selected = st.selectbox("Select a movie you like", movies["title"].tolist())
count = st.slider("Number of recommendations", 3, 10, 5)

if st.button("Recommend movies", type="primary"):
    movie_index = movies.index[movies["title"] == selected][0]
    scores = list(enumerate(similarity[movie_index]))
    scores = sorted(scores, key=lambda item: item[1], reverse=True)

    # Exclude the selected movie itself.
    recommendations = []
    for index, score in scores:
        if index != movie_index:
            recommendations.append({
                "Movie": movies.iloc[index]["title"],
                "Genres": movies.iloc[index]["genres"],
                "IMDb-style demo rating": movies.iloc[index]["rating"],
                "Similarity": round(float(score), 3),
            })
        if len(recommendations) == count:
            break

    st.subheader(f"Because you liked {selected}")
    st.dataframe(pd.DataFrame(recommendations), hide_index=True, use_container_width=True)

st.divider()
st.subheader("Browse the demo dataset")
st.dataframe(movies, hide_index=True, use_container_width=True)
st.caption("Ratings are illustrative demo values, not live ratings. Similarity is calculated from genre text using TF-IDF and cosine similarity.")
