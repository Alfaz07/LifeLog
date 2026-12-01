import time
import streamlit as st
import pandas as pd

from search_engine import LifeLogSearch

st.set_page_config(page_title="LifeLog", page_icon="🧠", layout="wide")
st.title("🧠 LifeLog")
st.caption("Your Personal Memory Search Engine")

DATA_FILE = "lifelog_custom_notes_500.csv"

@st.cache_data
def load_data():
    return pd.read_csv(DATA_FILE)

@st.cache_resource
def load_search_engine(dataframe):
    return LifeLogSearch(dataframe)

try:
    df = load_data()
except FileNotFoundError:
    st.error(f"Could not find {DATA_FILE}. Put the CSV beside app.py.")
    st.stop()

st.metric("Total notes", len(df))
st.metric("Categories", df["category"].nunique())

with st.spinner("Preparing the search models..."):
    engine = load_search_engine(df)

st.divider()
st.subheader("Search your memories")

query = st.text_input(
    "Enter a question",
    placeholder="What did I learn about Python?"
)
method = st.selectbox("Search method", ["TF-IDF", "Semantic Search"])
top_n = st.slider("Number of results", 1, 20, 5)

categories = ["All"] + sorted(
    df["category"].dropna().astype(str).unique().tolist()
)
category = st.selectbox("Category filter", categories)

if st.button("Search", type="primary"):
    if not query.strip():
        st.warning("Please enter a search query.")
    else:
        start = time.perf_counter()
        if method == "TF-IDF":
            results = engine.tfidf_search(query, top_n)
        else:
            results = engine.semantic_search(query, top_n)
        elapsed = time.perf_counter() - start

        if category != "All":
            subset = engine.df[engine.df["category"].astype(str) == category]
            if method == "TF-IDF":
                q_vec = engine.tfidf.transform([query])
                from sklearn.metrics.pairwise import cosine_similarity
                import numpy as np
                scores = cosine_similarity(
                    q_vec, engine.X_tfidf[subset.index]
                )[0]
                indices = np.argsort(scores)[::-1][:top_n]
                results = subset.iloc[indices][
                    ["note_id", "title", "category", "content"]
                ].copy()
                results["similarity"] = scores[indices]
            else:
                from sklearn.metrics.pairwise import cosine_similarity
                import numpy as np
                q_emb = engine.semantic_model.encode([query], convert_to_numpy=True)
                scores = cosine_similarity(q_emb, engine.embeddings[subset.index])[0]
                indices = np.argsort(scores)[::-1][:top_n]
                results = subset.iloc[indices][
                    ["note_id", "title", "category", "content"]
                ].copy()
                results["similarity"] = scores[indices]

        st.caption(f"Search time: {elapsed:.4f} seconds (timing excludes category reranking)")
        st.subheader("Results")
        if results.empty:
            st.info("No notes found for this category.")
        else:
            for _, row in results.iterrows():
                with st.expander(
                    f"{row['title']} · Note {row['note_id']} · "
                    f"Score {float(row['similarity']):.3f}"
                ):
                    st.write("**Category:**", row["category"])
                    st.write(row["content"])