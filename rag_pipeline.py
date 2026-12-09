
import os
import streamlit as st

from dotenv import load_dotenv
from google import genai

from pdf_processor import extract_text
from text_chunking import create_chunks
from embeddings import generate_embeddings, load_embedding_model
from vector_store import create_vector_store, search_similar_chunks


# ==========================================
# 1. GEMINI API CONFIGURATION
# ==========================================

load_dotenv()

try:
    api_key = st.secrets["GEMINI_API_KEY"]
except (KeyError, FileNotFoundError):
    api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError(
        "GEMINI_API_KEY not found. Configure it in .env "
        "or Streamlit Cloud Secrets."
    )

client = genai.Client(api_key=api_key)


# ==========================================
# 2. PDF PROCESSING
# ==========================================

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


# ==========================================
# 3. CREATE FAISS VECTOR INDEX
# ==========================================

def create_pdf_index(pdf_path):

    all_chunks = process_pdf(pdf_path)

    if not all_chunks:
        raise ValueError("No readable text found in PDF.")

    chunk_texts = [
        chunk["text"] for chunk in all_chunks
    ]

    embeddings = generate_embeddings(chunk_texts)

    index = create_vector_store(embeddings)

    print("FAISS index created successfully!")
    print("Total vectors:", index.ntotal)

    return index, all_chunks


# ==========================================
# 4. RETRIEVE RELEVANT PDF CHUNKS
# ==========================================

def retrieve_context(question, index, all_chunks, top_k=3):

    model = load_embedding_model()

    results = search_similar_chunks(
        question,
        index,
        all_chunks,
        model=model,
        top_k=top_k
    )

    return results


# ==========================================
# 5. GENERATE ANSWER USING GEMINI
# ==========================================

def generate_answer(question, retrieved_chunks):

    if not retrieved_chunks:

        return (
            "I could not find relevant information "
            "in the uploaded PDF."
        )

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
2. Identify the language used by the user.
3. Answer in the SAME language as the question.
4. Use ONLY the information in the PDF context.
5. Explain answers in simple and natural language.
6. Include relevant PDF page numbers.
7. If the answer is not available in the PDF,
   clearly state that it was not found.
8. Do not invent facts.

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


# ==========================================
# 6. COMPLETE RAG PIPELINE
# ==========================================

def ask_pdf(question, index, all_chunks):

    retrieved_chunks = retrieve_context(
        question,
        index,
        all_chunks,
        top_k=3
    )

    answer = generate_answer(
        question,
        retrieved_chunks
    )

    return {
        "question": question,
        "answer": answer,
        "sources": retrieved_chunks
    }


# ==========================================
# 7. LOCAL TESTING
# ==========================================

if __name__ == "__main__":

    pdf_path = "Compiler_Design_Complete_Compiled_Notes.pdf"

    print("\n================================")
    print("          DOCUMIND AI")
    print(" MULTILINGUAL PDF ASSISTANT")
    print("================================")

    print("\nProcessing PDF...")

    index, all_chunks = create_pdf_index(pdf_path)

    print("\nDocuMind AI is ready!")
    print("Ask questions in English, Hindi or Hinglish.")
    print("Type 'exit' to quit.")

    while True:

        question = input("\nAsk a question: ").strip()

        if question.lower() == "exit":

            print("\nThank you for using DocuMind AI!")
            break

        if not question:

            print("Please enter a question.")
            continue

        try:

            result = ask_pdf(
                question,
                index,
                all_chunks
            )

            print("\nAnswer:")
            print(result["answer"])

            print("\nRetrieved sources:")

            for source in result["sources"]:

                print(
                    f"Page {source['page']} "
                    f"(Similarity: "
                    f"{source['similarity']:.3f})"
                )

        except Exception as error:

            print("\nSomething went wrong:", error)

