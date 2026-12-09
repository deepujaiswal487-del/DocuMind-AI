
from pdf_processor import extract_text
from text_chunking import create_chunks
from embeddings import generate_embeddings, load_embedding_model
from vector_store import create_vector_store, search_similar_chunks

from google import genai
from dotenv import load_dotenv
import os

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file")

client = genai.Client(api_key=api_key)


def process_pdf(pdf_path):
    pages = extract_text(pdf_path)
    all_chunks = []

    for page in pages:
        chunks = create_chunks(page["text"])

        for chunk in chunks:
            if chunk.strip():
                all_chunks.append({
                    "text": chunk,
                    "page": page["page"]
                })

    print("Total pages:", len(pages))
    print("Total chunks:", len(all_chunks))

    return all_chunks


def create_pdf_index(pdf_path):
    all_chunks = process_pdf(pdf_path)

    if not all_chunks:
        raise ValueError("No readable text found in PDF.")

    chunk_texts = [chunk["text"] for chunk in all_chunks]

    embeddings = generate_embeddings(chunk_texts)
    index = create_vector_store(embeddings)

    print("FAISS index created successfully!")
    print("Total vectors:", index.ntotal)

    return index, all_chunks


def retrieve_context(question, index, all_chunks, top_k=3):
    model = load_embedding_model()

    return search_similar_chunks(
        question,
        index,
        all_chunks,
        model=model,
        top_k=top_k
    )


def generate_answer(question, retrieved_chunks):

    if not retrieved_chunks:
        return "I could not find relevant information in the PDF."

    context = ""

    for chunk in retrieved_chunks:
        context += (
            f"\nPage {chunk['page']}:\n"
            f"{chunk['text']}\n"
        )

    prompt = f"""
You are DocuMind AI, a multilingual PDF
question-answering assistant.

INSTRUCTIONS:
1. Understand English, Hindi and Hinglish.
2. Answer in the same language as the question.
3. Use only the provided PDF context.
4. Explain in simple language.
5. Include relevant PDF page numbers.
6. If information is unavailable, say so clearly.

PDF CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text


def ask_pdf(question, index, all_chunks):
    retrieved_chunks = retrieve_context(
        question, index, all_chunks, top_k=3
    )

    answer = generate_answer(question, retrieved_chunks)

    return {
        "question": question,
        "answer": answer,
        "sources": retrieved_chunks
    }
