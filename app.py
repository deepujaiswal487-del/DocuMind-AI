
import streamlit as st
import tempfile
import os
import hashlib

from rag_pipeline import create_pdf_index, ask_pdf

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📚",
    layout="wide"
)

# Initialize session state
if "index" not in st.session_state:
    st.session_state.index = None

if "all_chunks" not in st.session_state:
    st.session_state.all_chunks = None

if "file_hash" not in st.session_state:
    st.session_state.file_hash = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# Frontend
st.title("📚 DocuMind AI")
st.subheader("Multilingual PDF Question Answering System")

st.write(
    "Upload your PDF and ask questions in English, Hindi or Hinglish."
)

st.sidebar.title("Document Settings")

uploaded_file = st.sidebar.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)


# Process uploaded PDF
if uploaded_file is not None:

    pdf_bytes = uploaded_file.getvalue()
    current_hash = hashlib.md5(pdf_bytes).hexdigest()

    if current_hash != st.session_state.file_hash:

        temp_path = None

        try:
            with st.spinner(
                "Processing PDF and creating AI index..."
            ):
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".pdf"
                ) as temp_file:

                    temp_file.write(pdf_bytes)
                    temp_path = temp_file.name

                index, all_chunks = create_pdf_index(temp_path)

                st.session_state.index = index
                st.session_state.all_chunks = all_chunks
                st.session_state.file_hash = current_hash
                st.session_state.chat_history = []

            st.success("PDF processed successfully!")

        except Exception as error:
            st.error(f"PDF processing failed: {error}")

        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

    else:
        st.success("PDF is ready! Ask your questions below.")


# Chat interface
if st.session_state.index is not None:

    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):
            st.write(message["content"])

    question = st.chat_input("Ask a question about your PDF...")

    if question:

        st.session_state.chat_history.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):

            with st.spinner("Finding answer..."):

                try:
                    result = ask_pdf(
                        question,
                        st.session_state.index,
                        st.session_state.all_chunks
                    )

                    st.write(result["answer"])

                    with st.expander("View PDF sources"):
                        for source in result["sources"]:
                            st.write(
                                f"Page {source['page']} "
                                f"| Similarity: "
                                f"{source['similarity']:.3f}"
                            )

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": result["answer"]
                    })

                except Exception as error:
                    st.error(f"Something went wrong: {error}")

else:
    st.info("Please upload a PDF to start chatting.")

