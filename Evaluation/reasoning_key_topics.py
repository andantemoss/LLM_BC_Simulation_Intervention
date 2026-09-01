from bertopic import BERTopic
from umap import UMAP
from hdbscan import HDBSCAN
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer
from bertopic.vectorizers import ClassTfidfTransformer
from bertopic.representation import KeyBERTInspired, MaximalMarginalRelevance
from sklearn.feature_extraction import text
from bertopic.representation import PartOfSpeech
import re

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import pandas as pd
import textwrap

all_dfs = []

for i in range(5):
    file_path = f"02_MODEL_OUTPUTS/50_Agents_EXP1_google_gemma-4-e4b_RUN{i}_aggdata_v2/Experiment_1_user_responses.csv"    
    df = pd.read_csv(file_path)
    df["run_id"] = i  
    all_dfs.append(df)

combined_df = pd.concat(all_dfs, ignore_index=True)

df = combined_df.loc[combined_df['question'] == "Breast cancer screening is expensive"]

# Extract embeddings
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# Reduce dimensionality
umap_model = UMAP(n_neighbors=10, n_components=5, min_dist=0.0, metric='cosine', random_state=42)

# Cluster reduced embeddings
hdbscan_model = HDBSCAN(min_cluster_size=15, metric='euclidean', cluster_selection_method='eom', prediction_data=True)

custom_stop_words = [
    "breast",
    "cancer",
    "participant",
]

stop_words = text.ENGLISH_STOP_WORDS.union(custom_stop_words)

# Tokenize topics
vectorizer_model = CountVectorizer(stop_words="english", ngram_range=(1, 2), min_df=3)

# Create topic representation
ctfidf_model = ClassTfidfTransformer(bm25_weighting=True,
    reduce_frequent_words=True
)
topic_model = BERTopic(
    embedding_model=embedding_model, # Step 1 - Extract embeddings
    umap_model=umap_model, # Step 2 - Reduce dimensionality
    hdbscan_model=hdbscan_model, # Step 3 - Cluster reduced embeddings
    vectorizer_model=vectorizer_model, # Step 4 - Tokenize topics
    ctfidf_model=ctfidf_model, # Step 5 - Extract topic words
    representation_model={
        "Main": KeyBERTInspired(),
        "Part of Speech":PartOfSpeech("en_core_web_sm")
    },
    nr_topics="auto",
    calculate_probabilities=True,
    verbose=True

)

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)    # Remove punctuation
    text = re.sub(r"\b\d+\b", " ", text)     # Remove  numbers
    text = re.sub(r"\s+", " ", text).strip()     # Collapse whitespace
    return text

docs = df["reasoning"].apply(clean_text).tolist()

topics, probs = topic_model.fit_transform(docs)
topic_model.update_topics(docs, representation_model=MaximalMarginalRelevance(diversity=0.9))
print(topic_model.get_topic_info())
