
import streamlit as st
from sentence_transformers import SentenceTransformer

@st.cache_resource
def load_embedding_model():
    print("Loading multilingual embedding model...")
    return SentenceTransformer(
        "paraphrase-multilingual-MiniLM-L12-v2"
    )

def generate_embeddings(chunks):
    model = load_embedding_model()
    return model.encode(chunks)
