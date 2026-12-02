import os
import ssl
import zipfile
import urllib.request

import pandas as pd

try:
    import certifi
except ImportError:
    certifi = None

URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT_DIR, "data")
DATASET_DIR = os.path.join(DATA_DIR, "ml-latest-small")


def _download(url, dest):
    """Try verified SSL with certifi first, then the system default,
    and finally an unverified connection (the dataset is public, non-sensitive)."""
    contexts = []
    if certifi is not None:
        contexts.append(("certifi", ssl.create_default_context(cafile=certifi.where())))
    contexts.append(("system", ssl.create_default_context()))
    unverified = ssl.create_default_context()
    unverified.check_hostname = False
    unverified.verify_mode = ssl.CERT_NONE
    contexts.append(("unverified", unverified))

    last_err = None
    for name, ctx in contexts:
        try:
            with urllib.request.urlopen(url, context=ctx, timeout=60) as resp, open(dest, "wb") as f:
                f.write(resp.read())
            if name == "unverified":
                print("Note: downloaded without SSL verification (public dataset).")
            return
        except Exception as e:
            last_err = e
            print(f"Download attempt with {name} SSL failed: {e}")
    raise RuntimeError(
        "Could not download the dataset automatically.\n"
        "Manual fix: open this link in your browser:\n"
        f"  {url}\n"
        f"Then extract the zip so this file exists:\n"
        f"  {os.path.join(DATASET_DIR, 'ratings.csv')}\n"
        f"Last error: {last_err}"
    )


def download_data():
    """Download and extract MovieLens (small) if not already present."""
    if os.path.exists(os.path.join(DATASET_DIR, "ratings.csv")):
        return
    os.makedirs(DATA_DIR, exist_ok=True)
    zip_path = os.path.join(DATA_DIR, "ml-latest-small.zip")
    print("Downloading MovieLens dataset...")
    _download(URL, zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(DATA_DIR)
    os.remove(zip_path)
    print("Dataset ready.")


def load_data():
    """Returns (movies_df, ratings_df)."""
    download_data()
    movies = pd.read_csv(os.path.join(DATASET_DIR, "movies.csv"))
    ratings = pd.read_csv(os.path.join(DATASET_DIR, "ratings.csv"))
    return movies, ratings