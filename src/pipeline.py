from .content_based import ContentBasedRecommender
from .collaborative import SVDRecommender
from .popularity import PopularityRecommender
from .hybrid import HybridRecommender


def build_system(movies, ratings, alpha=0.7, n_factors=50):
    content = ContentBasedRecommender().fit(movies)
    cf = SVDRecommender(n_factors=n_factors).fit(ratings)
    popularity = PopularityRecommender().fit(ratings, movies)
    hybrid = HybridRecommender(content, cf, popularity, alpha=alpha).fit(ratings)
    return content, cf, popularity, hybrid