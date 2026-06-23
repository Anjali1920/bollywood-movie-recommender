"""
recommender.py
---------------
Hybrid Bollywood movie recommender:

1. Content-based: TF-IDF over a "soup" of genres + director + cast + overview,
   scored with cosine similarity -> "movies like X".
2. Popularity: IMDb-style weighted rating (rating x confidence from vote count)
   -> "what's actually good", used for the Most Popular tab and as a tie-breaker.
3. Hybrid: normalized similarity blended with normalized popularity, so
   recommendations are both *similar* and *good*, not just one or the other.

No user-ratings collaborative filtering is used: no public dataset of real
human ratings on Bollywood films exists at the scale needed (see README).
"""

import ast
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "movies_clean.csv"


def _parse_list(val):
    if isinstance(val, list):
        return val
    if pd.isna(val):
        return []
    try:
        parsed = ast.literal_eval(val)
        return parsed if isinstance(parsed, list) else []
    except (ValueError, SyntaxError):
        return []


def load_movies(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in ["genres", "director", "cast"]:
        df[col] = df[col].apply(_parse_list)
    df["overview"] = df["overview"].fillna("")
    df["imdb_rating"] = pd.to_numeric(df["imdb_rating"], errors="coerce")
    df["imdb_votes"] = pd.to_numeric(df["imdb_votes"], errors="coerce")
    return df


def _make_soup(row, cast_n=5) -> str:
    """Build the text blob TF-IDF will vectorize for one movie.
    Names are squashed to single tokens (e.g. 'Amitabh Bachchan' -> 'amitabhbachchan')
    so 'Amitabh' alone doesn't get conflated with every other 'Amit'."""
    genres = [g.lower().replace(" ", "") for g in row["genres"]]
    directors = [d.lower().replace(" ", "") for d in row["director"]]
    cast = [c.lower().replace(" ", "") for c in row["cast"][:cast_n]]
    # genres and director repeated for extra weight relative to plot text
    parts = genres * 3 + directors * 2 + cast * 2 + [row["overview"]]
    return " ".join(parts)


class BollywoodRecommender:
    def __init__(self, df: pd.DataFrame):
        self.df = df.reset_index(drop=True)
        self.df["soup"] = self.df.apply(_make_soup, axis=1)

        self._vectorizer = TfidfVectorizer(
            stop_words="english", min_df=1, max_features=20000
        )
        self._tfidf_matrix = self._vectorizer.fit_transform(self.df["soup"])

        self._title_to_idx = {
            title.lower(): idx for idx, title in enumerate(self.df["title"])
        }

        self._popularity_norm = self._normalize(self.df["weighted_score"])

    @staticmethod
    def _normalize(series: pd.Series) -> pd.Series:
        s = series.fillna(series.min() if series.notna().any() else 0)
        lo, hi = s.min(), s.max()
        if hi - lo < 1e-9:
            return pd.Series(0.5, index=series.index)
        return (s - lo) / (hi - lo)

    def find_title(self, query: str):
        """Fuzzy-ish lookup: exact, then substring match."""
        q = query.lower().strip()
        if q in self._title_to_idx:
            return self._title_to_idx[q]
        matches = [i for t, i in self._title_to_idx.items() if q in t]
        return matches[0] if matches else None

    def similar_to(self, title: str, top_n: int = 10) -> pd.DataFrame:
        idx = self.find_title(title)
        if idx is None:
            return pd.DataFrame()
        sims = cosine_similarity(self._tfidf_matrix[idx], self._tfidf_matrix).flatten()
        sim_norm = self._normalize(pd.Series(sims))

        hybrid = 0.7 * sim_norm + 0.3 * self._popularity_norm
        order = np.argsort(-hybrid.values)
        order = [i for i in order if i != idx][:top_n]

        result = self.df.iloc[order][
            ["title", "year", "genres", "imdb_rating", "imdb_votes"]
        ].copy()
        result["similarity"] = sims[order]
        result["hybrid_score"] = hybrid.values[order]
        return result.reset_index(drop=True)

    def top_popular(self, top_n: int = 10, genre: str | None = None) -> pd.DataFrame:
        df = self.df
        if genre:
            df = df[df["genres"].apply(lambda gs: genre.lower() in [g.lower() for g in gs])]
        df = df.dropna(subset=["weighted_score"])
        return (
            df.sort_values("weighted_score", ascending=False)
            .head(top_n)[["title", "year", "genres", "imdb_rating", "imdb_votes"]]
            .reset_index(drop=True)
        )

    def recommend_by_preferences(
        self, genres: list[str] = None, actors: list[str] = None,
        directors: list[str] = None, top_n: int = 10
    ) -> pd.DataFrame:
        """Cold-start path: no seed movie, just stated taste. Builds a synthetic
        query soup from the preferences and ranks all movies against it."""
        genres = genres or []
        actors = actors or []
        directors = directors or []

        query_terms = (
            [g.lower().replace(" ", "") for g in genres] * 3
            + [d.lower().replace(" ", "") for d in directors] * 2
            + [a.lower().replace(" ", "") for a in actors] * 2
        )
        if not query_terms:
            return self.top_popular(top_n)

        query_vec = self._vectorizer.transform([" ".join(query_terms)])
        sims = cosine_similarity(query_vec, self._tfidf_matrix).flatten()
        sim_norm = self._normalize(pd.Series(sims))
        hybrid = 0.6 * sim_norm + 0.4 * self._popularity_norm

        order = np.argsort(-hybrid.values)[:top_n]
        result = self.df.iloc[order][
            ["title", "year", "genres", "imdb_rating", "imdb_votes"]
        ].copy()
        result["match_score"] = sims[order]
        return result.reset_index(drop=True)


def build_recommender() -> BollywoodRecommender:
    df = load_movies()
    return BollywoodRecommender(df)


if __name__ == "__main__":
    rec = build_recommender()
    print(f"Loaded {len(rec.df)} movies.\n")

    print("=== Top 10 Most Popular ===")
    print(rec.top_popular(10)[["title", "year", "imdb_rating"]].to_string(index=False))

    print("\n=== Movies like '3 Idiots' ===")
    print(rec.similar_to("3 Idiots", 10)[["title", "year", "similarity"]].to_string(index=False))

    print("\n=== Cold start: Comedy + Aamir Khan ===")
    print(
        rec.recommend_by_preferences(genres=["Comedy"], actors=["Aamir Khan"], top_n=10)
        [["title", "year", "match_score"]].to_string(index=False)
    )
