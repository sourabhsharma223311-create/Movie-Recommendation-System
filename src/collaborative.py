import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD


class SVDRecommender:
    """Collaborative filtering via matrix factorization on mean-centered ratings."""

    def __init__(self, n_factors=50, random_state=42):
        self.n_factors = n_factors
        self.random_state = random_state

    def fit(self, ratings):
        self.user_ids = np.sort(ratings["userId"].unique())
        self.item_ids = np.sort(ratings["movieId"].unique())
        self.u_idx = {u: i for i, u in enumerate(self.user_ids)}
        self.i_idx = {m: i for i, m in enumerate(self.item_ids)}

        rows = ratings["userId"].map(self.u_idx).values
        cols = ratings["movieId"].map(self.i_idx).values
        shape = (len(self.user_ids), len(self.item_ids))

        self.global_mean = ratings["rating"].mean()
        user_mean = ratings.groupby("userId")["rating"].mean()
        self.user_means = user_mean.reindex(self.user_ids).values

        centered = ratings["rating"].values - self.user_means[rows]
        matrix = csr_matrix((centered, (rows, cols)), shape=shape)
        self.seen = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=shape)

        n_comp = max(1, min(self.n_factors, min(shape) - 1))
        svd = TruncatedSVD(n_components=n_comp, random_state=self.random_state)
        self.user_factors = svd.fit_transform(matrix)
        self.item_factors = svd.components_.T
        return self

    def predict(self, user_id, movie_id):
        if user_id not in self.u_idx:
            return self.global_mean
        u = self.u_idx[user_id]
        if movie_id not in self.i_idx:
            return self.user_means[u]
        i = self.i_idx[movie_id]
        pred = self.user_means[u] + self.user_factors[u] @ self.item_factors[i]
        return float(np.clip(pred, 0.5, 5.0))

    def score_all_items(self, user_id):
        """Predicted rating for every item. Series indexed by movieId."""
        if user_id not in self.u_idx:
            return pd.Series(self.global_mean, index=self.item_ids)
        u = self.u_idx[user_id]
        scores = self.user_means[u] + self.item_factors @ self.user_factors[u]
        return pd.Series(scores, index=self.item_ids)

    def seen_items(self, user_id):
        if user_id not in self.u_idx:
            return set()
        u = self.u_idx[user_id]
        return set(self.item_ids[self.seen[u].indices])

    def recommend(self, user_id, n=10, min_ratings_filter=None):
        scores = self.score_all_items(user_id)
        scores = scores.drop(labels=list(self.seen_items(user_id)), errors="ignore")
        if min_ratings_filter is not None:
            scores = scores[scores.index.isin(min_ratings_filter)]
        return scores.nlargest(n)