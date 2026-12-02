import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


class ContentBasedRecommender:
    """Recommends movies using TF-IDF over genres + release decade."""

    def __init__(self):
        self.movies = None
        self.tfidf_matrix = None
        self.id_to_idx = {}

    @staticmethod
    def _build_text(row):
        genres = row["genres"]
        genres = "" if genres == "(no genres listed)" else genres.replace("-", "").replace("|", " ")
        year = row["year"]
        decade = f"decade{int(year) // 10 * 10}" if pd.notna(year) else ""
        return f"{genres} {decade}".strip()

    def fit(self, movies):
        self.movies = movies.reset_index(drop=True).copy()
        self.movies["year"] = (
            self.movies["title"].str.extract(r"\((\d{4})\)\s*$")[0].astype(float)
        )
        self.movies["text"] = self.movies.apply(self._build_text, axis=1)
        vectorizer = TfidfVectorizer(token_pattern=r"[A-Za-z0-9]+", lowercase=True)
        self.tfidf_matrix = vectorizer.fit_transform(self.movies["text"])
        self.id_to_idx = {mid: i for i, mid in enumerate(self.movies["movieId"])}
        return self

    def find_movie(self, query):
        mask = self.movies["title"].str.contains(query, case=False, regex=False)
        return self.movies.loc[mask, ["movieId", "title", "genres"]]

    def similar_movies(self, movie_id, n=10):
        idx = self.id_to_idx[movie_id]
        sims = linear_kernel(self.tfidf_matrix[idx], self.tfidf_matrix).ravel()
        sims[idx] = -1  # exclude itself
        top = np.argsort(-sims)[:n]
        out = self.movies.iloc[top][["movieId", "title", "genres"]].copy()
        out["similarity"] = sims[top].round(3)
        return out.reset_index(drop=True)

    def profile_scores(self, liked_movie_ids):
        """Similarity of every movie to the average profile of liked movies.
        Returns a Series indexed by movieId."""
        idxs = [self.id_to_idx[m] for m in liked_movie_ids if m in self.id_to_idx]
        if not idxs:
            return pd.Series(0.0, index=self.movies["movieId"].values)
        profile = np.asarray(self.tfidf_matrix[idxs].mean(axis=0))
        sims = linear_kernel(profile, self.tfidf_matrix).ravel()
        return pd.Series(sims, index=self.movies["movieId"].values)