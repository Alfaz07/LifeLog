import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

from preprocessing import prepare_dataframe

class LifeLogSearch:
    """TF-IDF and semantic search over LifeLog notes."""

    def __init__(self, df, semantic_model_name="all-MiniLM-L6-v2"):
        self.df = prepare_dataframe(df).reset_index(drop=True)

        self.tfidf = TfidfVectorizer(max_features=1000)
        self.X_tfidf = self.tfidf.fit_transform(self.df["clean_content"])

        # Downloads the model the first time it is used.
        self.semantic_model = SentenceTransformer(semantic_model_name)
        self.embeddings = self.semantic_model.encode(
            self.df["content"].tolist(),
            convert_to_numpy=True,
            show_progress_bar=True
        )

    def _format_results(self, scores, top_n):
        top_n = min(int(top_n), len(self.df))
        indices = np.argsort(scores)[::-1][:top_n]
        results = self.df.iloc[indices][
            ["note_id", "title", "category", "content"]
        ].copy()
        results["similarity"] = scores[indices]
        return results.reset_index(drop=True)

    def tfidf_search(self, query, top_n=5):
        query_vector = self.tfidf.transform([query])
        scores = cosine_similarity(query_vector, self.X_tfidf)[0]
        return self._format_results(scores, top_n)

    def semantic_search(self, query, top_n=5):
        query_embedding = self.semantic_model.encode(
            [query], convert_to_numpy=True
        )
        scores = cosine_similarity(query_embedding, self.embeddings)[0]
        return self._format_results(scores, top_n)
