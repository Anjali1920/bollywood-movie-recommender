"""
app.py
------
Streamlit front-end for the Bollywood Movie Recommender.

Run with:  streamlit run src/app.py
"""

import sys
from pathlib import Path

import pandas as pd
import altair as alt
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent))
from recommender import build_recommender  # noqa: E402

st.set_page_config(
    page_title="Bollywood Movie Recommender",
    page_icon="🎬",
    layout="wide",
)

# ---------- styling ----------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700;900&family=Mukta:wght@400;600&display=swap');

    .marquee-title {
        font-family: 'Playfair Display', serif;
        font-weight: 900;
        font-size: 3rem;
        background: linear-gradient(90deg, #E8A33D, #C9462C 60%, #8B1E3F);
        -webkit-background-clip: text;
        background-clip: text;
        color: transparent;
        margin-bottom: 0;
        letter-spacing: 0.5px;
    }
    .subtitle {
        font-family: 'Mukta', sans-serif;
        color: #C9B8A8;
        font-size: 1.05rem;
        margin-top: -8px;
    }
    .stat-card {
        background: #2B1620;
        border: 1px solid #4A2A35;
        border-radius: 10px;
        padding: 14px 18px;
        text-align: center;
    }
    .stat-number {
        font-family: 'Playfair Display', serif;
        font-size: 2rem;
        color: #E8A33D;
        font-weight: 700;
    }
    .stat-label {
        font-family: 'Mukta', sans-serif;
        color: #C9B8A8;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .movie-card {
        background: #2B1620;
        border-left: 3px solid #E8A33D;
        border-radius: 6px;
        padding: 10px 16px;
        margin-bottom: 8px;
    }
    .movie-title {
        font-family: 'Mukta', sans-serif;
        font-weight: 600;
        font-size: 1.05rem;
        color: #F5E9DC;
    }
    .movie-meta {
        font-family: 'Mukta', sans-serif;
        font-size: 0.85rem;
        color: #C9B8A8;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_recommender():
    return build_recommender()


rec = get_recommender()
df = rec.df

# ---------- header ----------
st.markdown('<p class="marquee-title">🎬 Bollywood Movie Recommender</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">Discover Hindi cinema using content-based similarity &amp; IMDb-weighted popularity</p>',
    unsafe_allow_html=True,
)
st.write("")

n_movies = len(df)
n_with_ratings = int(df["imdb_rating"].notna().sum())
n_directors = df["director"].apply(len).gt(0).sum()
year_min, year_max = int(df["year"].min()), int(df["year"].max())

c1, c2, c3, c4 = st.columns(4)
for col, number, label in zip(
    [c1, c2, c3, c4],
    [f"{n_movies:,}", f"{n_with_ratings:,}", f"{n_directors:,}", f"{year_min}–{year_max}"],
    ["Movies", "With IMDb Ratings", "Directors Catalogued", "Years Covered"],
):
    with col:
        st.markdown(
            f'<div class="stat-card"><div class="stat-number">{number}</div>'
            f'<div class="stat-label">{label}</div></div>',
            unsafe_allow_html=True,
        )

st.write("")
tab_rec, tab_analytics, tab_about = st.tabs(["🎥 Recommendations", "📊 Analytics", "ℹ️ About"])

# ---------- Recommendations tab ----------
with tab_rec:
    mode = st.radio(
        "How would you like recommendations?",
        ["Movies like one I already enjoy", "Build from my taste (genre / actor / director)"],
        horizontal=True,
    )

    if mode == "Movies like one I already enjoy":
        all_titles = sorted(df["title"].dropna().unique())
        default_idx = all_titles.index("3 Idiots") if "3 Idiots" in all_titles else 0
        chosen = st.selectbox("Pick a movie you like", all_titles, index=default_idx)
        top_n = st.slider("How many recommendations?", 5, 20, 10)

        if st.button("Find similar movies", type="primary"):
            results = rec.similar_to(chosen, top_n=top_n)
            if results.empty:
                st.warning("Couldn't find that title — try another.")
            else:
                st.subheader(f"Movies like *{chosen}*")
                for _, row in results.iterrows():
                    genres = ", ".join(row["genres"]) if row["genres"] else "—"
                    rating = f"⭐ {row['imdb_rating']:.1f}" if pd.notna(row["imdb_rating"]) else "Unrated"
                    st.markdown(
                        f"""<div class="movie-card">
                        <div class="movie-title">{row['title']} ({int(row['year']) if pd.notna(row['year']) else '—'})</div>
                        <div class="movie-meta">{genres} &nbsp;·&nbsp; {rating} &nbsp;·&nbsp; match {row['similarity']:.0%}</div>
                        </div>""",
                        unsafe_allow_html=True,
                    )

    else:
        all_genres = sorted({g for gs in df["genres"] for g in gs})
        all_actors = sorted({c for cs in df["cast"] for c in cs[:3]})  # lead-ish actors only
        all_directors = sorted({d for ds in df["director"] for d in ds})

        col_a, col_b, col_c = st.columns(3)
        with col_a:
            picked_genres = st.multiselect("Genres you enjoy", all_genres)
        with col_b:
            picked_actors = st.multiselect("Favourite actors", all_actors)
        with col_c:
            picked_directors = st.multiselect("Favourite directors", all_directors)

        top_n2 = st.slider("How many recommendations?", 5, 20, 10, key="topn2")

        if st.button("Recommend movies for me", type="primary"):
            results = rec.recommend_by_preferences(
                genres=picked_genres, actors=picked_actors,
                directors=picked_directors, top_n=top_n2,
            )
            if not picked_genres and not picked_actors and not picked_directors:
                st.info("No preferences picked — showing top popular movies instead.")
            st.subheader("Recommended for you")
            for _, row in results.iterrows():
                genres = ", ".join(row["genres"]) if row["genres"] else "—"
                rating = f"⭐ {row['imdb_rating']:.1f}" if pd.notna(row["imdb_rating"]) else "Unrated"
                st.markdown(
                    f"""<div class="movie-card">
                    <div class="movie-title">{row['title']} ({int(row['year']) if pd.notna(row['year']) else '—'})</div>
                    <div class="movie-meta">{genres} &nbsp;·&nbsp; {rating}</div>
                    </div>""",
                    unsafe_allow_html=True,
                )

# ---------- Analytics tab ----------
with tab_analytics:
    st.subheader("Dataset Analytics")

    st.markdown("##### Rating Distribution")
    rating_df = df.dropna(subset=["imdb_rating"]).copy()
    rating_df["rating_bucket"] = rating_df["imdb_rating"].round(0)
    bucket_counts = rating_df.groupby("rating_bucket").size().reset_index(name="count")
    chart = (
        alt.Chart(bucket_counts)
        .mark_bar(color="#E8A33D")
        .encode(
            x=alt.X("rating_bucket:O", title="IMDb Rating (rounded)"),
            y=alt.Y("count:Q", title="Number of Movies"),
            tooltip=["rating_bucket", "count"],
        )
        .properties(height=320)
    )
    st.altair_chart(chart, use_container_width=True)

    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown("##### 🔥 Most Popular Movies")
        popular = rec.top_popular(10)
        popular_display = popular[["title", "year", "imdb_rating", "imdb_votes"]].copy()
        popular_display.columns = ["Movie", "Year", "IMDb Rating", "Votes"]
        st.dataframe(popular_display, use_container_width=True, hide_index=True)

    with col_r:
        st.markdown("##### 🎭 Most Common Genres")
        genre_counts = (
            pd.Series([g for gs in df["genres"] for g in gs])
            .value_counts()
            .head(10)
            .reset_index()
        )
        genre_counts.columns = ["genre", "count"]
        genre_chart = (
            alt.Chart(genre_counts)
            .mark_bar(color="#8B1E3F")
            .encode(
                x=alt.X("count:Q", title="Movies"),
                y=alt.Y("genre:N", sort="-x", title=""),
                tooltip=["genre", "count"],
            )
            .properties(height=320)
        )
        st.altair_chart(genre_chart, use_container_width=True)

    st.markdown("##### Movies Released Per Decade")
    decade_df = df.dropna(subset=["year"]).copy()
    decade_df["decade"] = (decade_df["year"] // 10 * 10).astype(int)
    decade_counts = decade_df.groupby("decade").size().reset_index(name="count")
    decade_chart = (
        alt.Chart(decade_counts)
        .mark_bar(color="#C9462C")
        .encode(
            x=alt.X("decade:O", title="Decade"),
            y=alt.Y("count:Q", title="Movies Released"),
            tooltip=["decade", "count"],
        )
        .properties(height=280)
    )
    st.altair_chart(decade_chart, use_container_width=True)

# ---------- About tab ----------
with tab_about:
    st.subheader("About this project")
    st.markdown(
        """
A hybrid content-based Bollywood movie recommender, inspired by Netflix-style
collaborative filtering apps — adapted to a domain where no large public
dataset of real human ratings exists.

**How it works**
- **Content similarity**: every movie is represented as a blend of its genres,
  director, lead cast, and plot overview, vectorized with TF-IDF and compared
  using cosine similarity.
- **Popularity**: an IMDb-style weighted rating (rating shrunk toward the
  dataset mean based on vote count) ranks movies by quality with confidence,
  not just raw star rating.
- **Hybrid score**: the Recommendations tab blends similarity and popularity
  so suggestions are both *alike* and *good*, not just one or the other.

**Why no collaborative filtering on real users?**
Unlike MovieLens (943 users, 100k ratings on Hollywood-heavy titles), there is
no public dataset of real human ratings on Bollywood films at meaningful
scale. Rather than simulate fake users — which would just reflect whatever
assumptions went into generating them — this app sticks to signals that trace
back to real data: actual genres, actual cast and crew, actual IMDb ratings
and vote counts.

**Data sources**
- [Bollywood Movie Dataset (2200 movies, 1951–2023)](https://github.com/devensinghbhagtani/Bollywood-Movie-Dataset) — genre, overview, director, cast
- [TIMDB — The Indian Movie Database (1950–2019)](https://github.com/pncnmnp/TIMDB) — genres, story, cast, IMDb rating & votes, director/writer crew

Both scraped from IMDb / Wikipedia, merged on IMDb ID.
        """
    )

st.write("")
st.caption("Built with Streamlit · scikit-learn TF-IDF & cosine similarity · Data from IMDb via public scraped datasets")
