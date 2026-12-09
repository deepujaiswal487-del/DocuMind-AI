
import faiss
import numpy as np


def create_vector_store(embeddings):

    # Convert embeddings into float32
    embeddings = np.asarray(embeddings, dtype="float32")

    # Normalize vectors for cosine similarity
    faiss.normalize_L2(embeddings)

    # Get embedding dimensions (384)
    dimension = embeddings.shape[1]

    # Create FAISS index
    index = faiss.IndexFlatIP(dimension)

    # Add embeddings to FAISS
    index.add(embeddings)

    return index


def search_similar_chunks(query, index, all_chunks, model, top_k=3):

    # Convert user question into embedding
    query_embedding = model.encode([query])
    query_embedding = np.asarray(query_embedding, dtype="float32")

    # Normalize question vector
    faiss.normalize_L2(query_embedding)

    # Search for similar chunks
    scores, indices = index.search(query_embedding, top_k)

    results = []

    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue

        results.append({
            "text": all_chunks[idx]["text"],
            "page": all_chunks[idx]["page"],
            "similarity": float(score)
        })

    return results
