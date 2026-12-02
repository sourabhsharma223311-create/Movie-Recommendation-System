import pandas as pd


def _minmax(s):
    rng = s.max() - s.min()
    return (s - s.min()) / rng if rng > 0 else s * 0.0


class HybridRecommender:
    """score = alpha * CF_score + (1 - alpha) * content_score"""

    def __init__(self, content, cf, popularity, alpha=0.7,
                 like_threshold=4.0, min_ratings=10):
        self.content = content
        self.cf = cf
        self.popularity = popularity
        self.alpha = alpha
        self.like_threshold = like_threshold
        self.min_ratings = min_ratings

    def fit(self, ratings):
        self.history = {u: g for u, g in ratings.groupby("userId")}
        counts = ratings.groupby("movieId").size()
        self.eligible = set(counts[counts >= self.min_ratings].index)
        self.movie_info = self.content.movies.set_index("movieId")
        return self

    def _format(self, scores):
        out = self.movie_info.loc[scores.index, ["title", "genres"]].copy()
        out["score"] = scores.values.round(3)
        return out.reset_index()

    def recommend(self, user_id, n=10):
        hist = self.history.get(user_id)
        if hist is None or hist.empty:
            return self.popularity.recommend(n)

        seen = set(hist["movieId"])
        liked = hist.loc[hist["rating"] >= self.like_threshold, "movieId"].tolist()
        if not liked:
            liked = hist.nlargest(5, "rating")["movieId"].tolist()

        content_scores = _minmax(self.content.profile_scores(liked))
        cf_scores = _minmax(self.cf.score_all_items(user_id))
        cf_scores = cf_scores.reindex(content_scores.index).fillna(0.0)

        combined = self.alpha * cf_scores + (1 - self.alpha) * content_scores
        combined = combined[combined.index.isin(self.eligible)]
        combined = combined.drop(labels=list(seen), errors="ignore")
        return self._format(combined.nlargest(n))

    def recommend_for_new_user(self, liked_movie_ids, n=10):
        """Cold start: user just picked a few movies they like."""
        if not liked_movie_ids:
            return self.popularity.recommend(n)
        content_scores = _minmax(self.content.profile_scores(liked_movie_ids))
        pop_scores = _minmax(self.popularity.stats["score"])
        pop_scores = pop_scores.reindex(content_scores.index).fillna(0.0)

        combined = 0.7 * content_scores + 0.3 * pop_scores
        combined = combined[combined.index.isin(self.eligible)]
        combined = combined.drop(labels=list(liked_movie_ids), errors="ignore")
        return self._format(combined.nlargest(n))