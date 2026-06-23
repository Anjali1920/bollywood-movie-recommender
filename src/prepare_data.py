"""
prepare_data.py
----------------
Merges two raw Bollywood data sources into a single clean dataset:

1. data/bollywood_2200.csv   -> 2200 movies (2023-1951), has genre/overview/director/cast
   Source: github.com/devensinghbhagtani/Bollywood-Movie-Dataset

2. data/timdb_full.csv + timdb_crew.csv + timdb_crew_data.csv -> ~4300 movies (1950-2019)
   has genres/story/summary/actors/imdb_rating/imdb_votes, director via crew lookup
   Source: github.com/pncnmnp/TIMDB

Both are merged on imdb_id (tt-prefixed). Where both sources have a movie,
TIMDB's rating/votes are kept (we need those for the popularity score) and
the richer of the two overviews/genre lists is kept.

Output: data/movies_clean.csv
Columns: imdb_id, title, year, genres, director, cast, overview,
         imdb_rating, imdb_votes, weighted_score
"""

import re
import ast
import numpy as np
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_2200():
    df = pd.read_csv(DATA_DIR / "bollywood_2200.csv")
    df = df.rename(columns={
        "movie_id": "imdb_id",
        "movie_name": "title",
    })
    df["genres"] = df["genre"].fillna("").apply(
        lambda s: [g.strip() for g in s.split(",") if g.strip()]
    )
    df["cast"] = df["cast"].fillna("").apply(
        lambda s: [c.strip() for c in s.split(",") if c.strip()]
    )
    df["director"] = df["director"].fillna("").apply(
        lambda s: [d.strip() for d in s.split(",") if d.strip()]
    )
    df["overview"] = df["overview"].fillna("")
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    return df[["imdb_id", "title", "year", "genres", "director", "cast", "overview"]]


def load_timdb():
    full = pd.read_csv(DATA_DIR / "timdb_full.csv", low_memory=False)
    crew = pd.read_csv(DATA_DIR / "timdb_crew.csv")
    crew_data = pd.read_csv(DATA_DIR / "timdb_crew_data.csv")

    crew_id_to_name = dict(zip(crew_data["crew_id"], crew_data["name"]))

    def resolve_directors(id_string):
        if pd.isna(id_string):
            return []
        ids = [i.strip() for i in str(id_string).split("|") if i.strip()]
        return [crew_id_to_name.get(i, "") for i in ids if crew_id_to_name.get(i)]

    crew["director_names"] = crew["directors"].apply(resolve_directors)
    director_map = dict(zip(crew["imdb_id"], crew["director_names"]))

    full["director"] = full["imdb_id"].map(director_map)
    full["director"] = full["director"].apply(lambda x: x if isinstance(x, list) else [])

    full["genres"] = full["genres"].fillna("").apply(
        lambda s: [g.strip() for g in s.split("|") if g.strip()]
    )
    full["cast"] = full["actors"].fillna("").apply(
        lambda s: [c.strip() for c in s.split("|") if c.strip()]
    )
    # Prefer 'story', fall back to 'summary'
    full["overview"] = full["story"].fillna(full["summary"]).fillna("")
    full["title"] = full["title_x"].fillna(full["title_y"])
    full["year"] = pd.to_numeric(full["year_of_release"], errors="coerce")
    full["imdb_rating"] = pd.to_numeric(full["imdb_rating"], errors="coerce")
    full["imdb_votes"] = pd.to_numeric(full["imdb_votes"], errors="coerce")

    return full[[
        "imdb_id", "title", "year", "genres", "director", "cast",
        "overview", "imdb_rating", "imdb_votes"
    ]]


def merge_sources(df_2200: pd.DataFrame, df_timdb: pd.DataFrame) -> pd.DataFrame:
    merged = pd.merge(
        df_timdb, df_2200, on="imdb_id", how="outer", suffixes=("_timdb", "_2200")
    )

    def pick(row, col):
        a, b = row.get(f"{col}_timdb"), row.get(f"{col}_2200")
        # prefer the non-null, and for lists prefer the longer one
        if isinstance(a, list) or isinstance(b, list):
            a = a if isinstance(a, list) else []
            b = b if isinstance(b, list) else []
            return a if len(a) >= len(b) else b
        if pd.isna(a) and pd.isna(b):
            return np.nan
        if pd.isna(a):
            return b
        if pd.isna(b):
            return a
        # both present: prefer timdb for numeric/text consistency, longer for strings
        if isinstance(a, str) and isinstance(b, str):
            return a if len(a) >= len(b) else b
        return a

    out = pd.DataFrame()
    out["imdb_id"] = merged["imdb_id"]
    for col in ["title", "year", "genres", "director", "cast", "overview"]:
        out[col] = merged.apply(lambda r: pick(r, col), axis=1)

    out["imdb_rating"] = merged["imdb_rating"]
    out["imdb_votes"] = merged["imdb_votes"]

    return out


def weighted_rating(df, m_quantile=0.70):
    """IMDB-style weighted rating (same formula IMDb uses for its Top 250)."""
    C = df["imdb_rating"].dropna().mean()
    m = df["imdb_votes"].dropna().quantile(m_quantile)

    def wr(row):
        v = row["imdb_votes"]
        r = row["imdb_rating"]
        if pd.isna(v) or pd.isna(r):
            return np.nan
        return (v / (v + m) * r) + (m / (v + m) * C)

    df["weighted_score"] = df.apply(wr, axis=1)
    return df


def clean_text_field(text):
    if pd.isna(text):
        return ""
    text = re.sub(r"\s+", " ", str(text)).strip()
    return text


def clean_title(title):
    """Strip Wikipedia-style disambiguation suffixes, e.g. 'Anand (1971 film)' -> 'Anand'."""
    if pd.isna(title):
        return title
    return re.sub(r"\s*\((?:\d{4}\s*film|film)\)\s*$", "", str(title)).strip()


def main():
    print("Loading 2200-movie dataset...")
    df_2200 = load_2200()
    print(f"  {len(df_2200)} rows")

    print("Loading TIMDB dataset...")
    df_timdb = load_timdb()
    print(f"  {len(df_timdb)} rows")

    print("Merging on imdb_id...")
    merged = merge_sources(df_2200, df_timdb)

    # Drop rows with no title or no genres at all (unusable for either engine)
    merged = merged[merged["title"].notna()]
    merged["genres"] = merged["genres"].apply(lambda x: x if isinstance(x, list) else [])
    merged["cast"] = merged["cast"].apply(lambda x: x if isinstance(x, list) else [])
    merged["director"] = merged["director"].apply(lambda x: x if isinstance(x, list) else [])
    merged["overview"] = merged["overview"].apply(clean_text_field)
    merged["title"] = merged["title"].apply(clean_title)
    merged = merged[(merged["genres"].apply(len) > 0) | (merged["overview"].str.len() > 0)]

    merged = weighted_rating(merged)

    merged = merged.sort_values("weighted_score", ascending=False, na_position="last")
    merged = merged.drop_duplicates(subset=["imdb_id"], keep="first")
    merged = merged.drop_duplicates(subset=["title", "year"], keep="first")
    merged = merged.reset_index(drop=True)

    out_path = DATA_DIR / "movies_clean.csv"
    merged.to_csv(out_path, index=False)
    print(f"\nSaved {len(merged)} unique movies to {out_path}")
    print(f"Movies with rating data: {merged['imdb_rating'].notna().sum()}")
    print(f"Year range: {int(merged['year'].min())}-{int(merged['year'].max())}")


if __name__ == "__main__":
    main()
