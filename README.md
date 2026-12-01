# LifeLog — NLP-Powered Personal Memory Search Engine

**Find your stored memories using natural language.**

LifeLog is an NLP-based personal memory search engine designed to help users retrieve information from their personal notes using keywords and natural-language queries.

Instead of manually browsing through hundreds of notes, users can search for information based on meaning and context. LifeLog combines traditional TF-IDF information retrieval with transformer-based semantic search to identify relevant notes.

## Problem Statement

People often store personal information, ideas, learning notes, plans, and experiences across different documents. As the number of notes increases, finding a specific piece of information becomes difficult.

Traditional keyword searches may fail when the search query uses different words from the original note.

**LifeLog addresses this problem by providing two search approaches:**

- **TF-IDF Search:** Finds relevant notes based on keyword importance.
- **Semantic Search:** Uses sentence embeddings to identify notes with similar meanings, even when the wording differs.

## Key Features

- Search personal notes using natural-language queries.
- TF-IDF-based keyword retrieval.
- Semantic search using Sentence Transformers.
- Cosine similarity for ranking search results.
- Text preprocessing and cleaning.
- Named Entity Recognition (NER) using spaCy.
- Date and entity extraction.
- K-Means clustering for exploring note groups.
- Category-based filtering.
- Interactive web interface built with Streamlit.
- Search result ranking with similarity scores.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming |
| Pandas & NumPy | Data handling |
| NLTK | Text preprocessing |
| spaCy | Named Entity Recognition |
| Scikit-learn | TF-IDF, cosine similarity, K-Means |
| Sentence Transformers | Semantic embeddings |
| Streamlit | Web application |
| Matplotlib & Seaborn | Data exploration and visualization |

## System Architecture

```text
             User
               |
               v
       Natural Language Query
               |
               v
        Streamlit Interface
               |
               v
          Search Engine
           /         \
          /           \
         v             v
    TF-IDF Search   Semantic Search
         |             |
         v             v
   Keyword Scores   Embeddings
         |             |
         v             v
         Cosine Similarity
                |
                v
         Rank Search Results
                |
                v
          Display Notes
```

## Project Dataset

The project initially uses a custom dataset containing 500 sample personal notes.

**Dataset fields:**

- `note_id` — Unique note identifier.
- `date` — Note creation date.
- `category` — Note category.
- `title` — Note title.
- `content` — Main note content.
- `tags` — Associated keywords.

The dataset includes categories such as:

- Study
- Work
- Personal
- Travel
- Finance
- Health & Wellbeing
- Ideas

The sample dataset is intended for development and experimentation. It is not a collection of real user memories.

## Search Methods

### 1. TF-IDF Search

TF-IDF (Term Frequency–Inverse Document Frequency) converts text into numerical vectors based on the importance of words.

The search query is transformed using the same vectorizer, and cosine similarity is used to rank matching notes.

### 2. Semantic Search

Semantic search uses the pre-trained `all-MiniLM-L6-v2` Sentence Transformer model.

It converts notes and queries into 384-dimensional embeddings. Cosine similarity compares their semantic representations to retrieve notes with similar meanings.

## Project Evaluation

The project explores information retrieval evaluation using:

- Precision@K
- Recall@K
- Reciprocal Rank (RR)
- Mean Reciprocal Rank (MRR)
- Search latency

A properly labelled relevance test set is required before reporting reliable Precision, Recall, and MRR results. Evaluation metrics should be calculated using human-judged relevant notes rather than similarity scores alone.

## Project Structure

```text
LifeLog/
│
├── app.py
├── preprocessing.py
├── search_engine.py
├── evaluation.py
│
├── lifelog_custom_notes_500.csv
├── life_log1.ipynb
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/LifeLog.git
```

### 2. Navigate to the project folder

```bash
cd LifeLog
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

**Note:** The first run may take longer because the Sentence Transformer model needs to be downloaded.

## Learning Outcomes

Through this project, I explored and implemented:

- Text preprocessing and NLP fundamentals.
- Bag of Words and TF-IDF vectorization.
- Cosine similarity and information retrieval.
- Transformer-based text embeddings.
- Named Entity Recognition.
- Unsupervised learning with K-Means.
- Search evaluation concepts.
- Building an interactive NLP application with Streamlit.
- Organizing a machine learning project into reusable Python modules.

## Future Improvements

- Store personal notes using an integrated database.
- Allow users to add, edit, and delete notes.
- Improve search relevance using labelled evaluation data.
- Add advanced date and entity-based filtering.
- Support multilingual personal notes.
- Explore privacy-focused local deployment.

## Project Status

**Core NLP search engine and Streamlit application implemented.**

Further improvements and evaluation are ongoing.

---

**Built as a hands-on Natural Language Processing and Data Science portfolio project.**
