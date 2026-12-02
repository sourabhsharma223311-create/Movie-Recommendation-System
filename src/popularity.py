import pandas as pd


class PopularityRecommender:
    """IMDB-style weighted rating. Good baseline and cold-start fallback."""

    def fit(self, ratings, movies, quantile=0.8):
        stats = ratings.groupby("movieId")["rating"].agg(["count", "mean"])
        C = ratings["rating"].mean()
        m = stats["count"].quantile(quantile)
        v, R = stats["count"], stats["mean"]
        stats["score"] = v / (v + m) * R + m / (v + m) * C
        self.stats = stats
        self.movies = movies.set_index("movieId")
        return self

    def recommend(self, n=10, exclude=None):
        s = self.stats["score"].sort_values(ascending=False)
        if exclude:
            s = s[~s.index.isin(exclude)]
        top = s.head(n)
        out = self.movies.loc[top.index, ["title", "genres"]].copy()
        out["score"] = top.values.round(3)
        out["ratings_count"] = self.stats.loc[top.index, "count"].values
        return out.reset_index()