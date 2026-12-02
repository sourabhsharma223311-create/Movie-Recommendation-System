import argparse

from src.data_loader import load_data
from src.pipeline import build_system
from src.evaluate import run_evaluation


def main():
    parser = argparse.ArgumentParser(description="Movie Recommendation System")
    sub = parser.add_subparsers(dest="command", required=True)

    p_sim = sub.add_parser("similar", help="Movies similar to a given title")
    p_sim.add_argument("title")
    p_sim.add_argument("-n", type=int, default=10)

    p_user = sub.add_parser("user", help="Recommendations for a user id")
    p_user.add_argument("user_id", type=int)
    p_user.add_argument("-n", type=int, default=10)

    p_pop = sub.add_parser("popular", help="Top popular movies")
    p_pop.add_argument("-n", type=int, default=10)

    sub.add_parser("evaluate", help="Evaluate all models")

    args = parser.parse_args()

    if args.command == "evaluate":
        run_evaluation()
        return

    movies, ratings = load_data()
    content, cf, popularity, hybrid = build_system(movies, ratings)

    if args.command == "similar":
        matches = content.find_movie(args.title)
        if matches.empty:
            print(f"No movie found matching '{args.title}'")
            return
        chosen = matches.iloc[0]
        print(f"Movies similar to: {chosen['title']}  ({chosen['genres']})\n")
        print(content.similar_movies(chosen["movieId"], args.n).to_string(index=False))
    elif args.command == "user":
        print(f"Top {args.n} recommendations for user {args.user_id}:\n")
        print(hybrid.recommend(args.user_id, args.n).to_string(index=False))
    elif args.command == "popular":
        print(popularity.recommend(args.n).to_string(index=False))


if __name__ == "__main__":
    main()