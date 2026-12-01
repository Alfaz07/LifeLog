import re
import string
import pandas as pd

def clean_text(text):
    """Lowercase text, remove digits/punctuation, and normalize whitespace."""
    text = str(text).lower()
    text = re.sub(r"\d+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\s+", " ", text).strip()

def prepare_dataframe(df):
    """Return a copy with a clean_content column."""
    df = df.copy()
    df["content"] = df["content"].fillna("").astype(str)
    df["clean_content"] = df["content"].apply(clean_text)
    return df
