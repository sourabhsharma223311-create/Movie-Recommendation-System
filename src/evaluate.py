import numpy as np
from sklearn.model_selection import train_test_split

from .data_loader import load_data
from .pipeline import build_system


def rmse_mae(cf, test):
    preds = np.array([cf.predict(u, m) for u, m in zip(test["userId"], test["movieId"])])
    actual = test["rating"].values
    rmse = float(np.sqrt(np.mean((preds - actual) ** 2)))
    mae = float(np.mean(np.abs(preds - actual)))
    return rmse, mae


def precision_recall_at_k(recommend_fn, test, users, k=10, threshold=4.0):
    relevant_by_user = {
        u: set(g.loc[g["rating"] >= threshold, "movieId"])
        for u, g in test.groupby("userId")
    }
    precisions, recalls = [], []
    for u in users:
        relevant = relevant_by_user.get(u, set())
        if not relevant:
            continue
        recs = set(recommend_fn(u, k))
        hits = len(recs & relevant)
        precisions.append(hits / k)
        recalls.append(hits / len(relevant))
    return float(np.mean(precisions)), float(np.mean(recalls))


def run_evaluation(k=10, sample_users=200):
    movies, ratings = load_data()
    train, test = train_test_split(ratings, test_size=0.2, random_state=42)
    print(f"Train: {len(train)} ratings | Test: {len(test)} ratings")

    content, cf, popularity, hybrid = build_system(movies, train)

    rmse, mae = rmse_mae(cf, test)
    print(f"\nSVD rating prediction -> RMSE: {rmse:.4f} | MAE: {mae:.4f}")

    rng = np.random.default_rng(42)
    eligible_users = test.loc[test["rating"] >= 4.0, "userId"].unique()
    users = rng.choice(eligible_users, size=min(sample_users, len(eligible_users)), replace=False)

    def pop_fn(u, k):
        seen = set(hybrid.history[u]["movieId"]) if u in hybrid.history else set()
        return popularity.recommend(k, exclude=seen)["movieId"].tolist()

    def svd_fn(u, k):
        return list(cf.recommend(u, k, min_ratings_filter=hybrid.eligible).index)

    def hybrid_fn(u, k):
        return hybrid.recommend(u, k)["movieId"].tolist()

    print(f"\nRanking metrics @ {k} on {len(users)} users (relevant = test rating >= 4):")
    print(f"{'Model':<12}{'Precision@K':>14}{'Recall@K':>12}")
    for name, fn in [("Popularity", pop_fn), ("SVD", svd_fn), ("Hybrid", hybrid_fn)]:
        p, r = precision_recall_at_k(fn, test, users, k=k)
        print(f"{name:<12}{p:>14.4f}{r:>12.4f}")