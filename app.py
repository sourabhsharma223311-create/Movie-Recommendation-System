import streamlit as st

from src.data_loader import load_data
from src.pipeline import build_system

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")


@st.cache_resource(show_spinner="Loading data and training models...")
def load_system():
    movies, ratings = load_data()
    content, cf, popularity, hybrid = build_system(movies, ratings)
    return movies, ratings, content, cf, popularity, hybrid


movies, ratings, content, cf, popularity, hybrid = load_system()
titles = sorted(movies["title"].tolist())
title_to_id = dict(zip(movies["title"], movies["movieId"]))

st.title("🎬 Movie Recommendation System")
st.caption("Hybrid recommender: collaborative filtering (SVD) + content-based (TF-IDF) + popularity")

tab1, tab2, tab3, tab4 = st.tabs(
    ["Similar movies", "For an existing user", "New user (cold start)", "Popular"]
)

with tab1:
    choice = st.selectbox("Pick a movie", titles, key="sim_movie")
    n = st.slider("How many?", 5, 30, 10, key="sim_n")
    if st.button("Find similar", key="sim_btn"):
        st.dataframe(content.similar_movies(title_to_id[choice], n), hide_index=True)

with tab2:
    user_id = st.selectbox("User ID", sorted(ratings["userId"].unique()))
    alpha = st.slider("Weight on collaborative filtering (alpha)", 0.0, 1.0, 0.7, 0.05)
    n = st.slider("How many?", 5, 30, 10, key="user_n")
    if st.button("Recommend", key="user_btn"):
        hybrid.alpha = alpha
        st.subheader("Because this user rated these highly")
        hist = hybrid.history[user_id].nlargest(5, "rating")
        shown = hist.merge(movies, on="movieId")[["title", "genres", "rating"]]
        st.dataframe(shown, hide_index=True)
        st.subheader("Recommended for them")
        st.dataframe(hybrid.recommend(user_id, n), hide_index=True)

with tab3:
    liked = st.multiselect("Select movies you like", titles, key="new_liked")
    n = st.slider("How many?", 5, 30, 10, key="new_n")
    if st.button("Get recommendations", key="new_btn"):
        liked_ids = [title_to_id[t] for t in liked]
        st.dataframe(hybrid.recommend_for_new_user(liked_ids, n), hide_index=True)

with tab4:
    n = st.slider("How many?", 5, 30, 10, key="pop_n")
    st.dataframe(popularity.recommend(n), hide_index=True)