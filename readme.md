# 📚 DocuMind AI – Multilingual PDF Question Answering System

DocuMind AI is an AI-powered PDF question-answering application that allows users to upload PDF documents and ask questions in English, Hindi, or Hinglish.

It uses **Retrieval-Augmented Generation (RAG)** to retrieve relevant information from uploaded documents and generate contextual answers using Google's Gemini API.

## 🚀 Features

- Upload and process PDF documents.
- Ask questions about PDF content.
- Supports English, Hindi, and Hinglish queries.
- Semantic search using multilingual embeddings.
- FAISS-based similarity search.
- AI-generated answers using Google Gemini.
- Displays relevant PDF page references.
- Interactive chat interface built with Streamlit.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Streamlit | Frontend interface |
| PyMuPDF | PDF text extraction |
| Sentence Transformers | Text embeddings |
| FAISS | Vector similarity search |
| NumPy | Numerical operations |
| Google Gemini API | Answer generation |

## 🧠 How It Works

1. **PDF Upload:** User uploads a PDF document.
2. **Text Extraction:** PyMuPDF extracts text from the PDF.
3. **Text Chunking:** Extracted text is divided into smaller chunks with overlap.
4. **Embedding Generation:** Sentence Transformer converts chunks into numerical vectors.
5. **Vector Storage:** FAISS stores and indexes the vectors.
6. **Similarity Search:** Relevant chunks are retrieved based on the user's question.
7. **Answer Generation:** Gemini generates an answer using the retrieved PDF context.

## 📂 Project Structure

```text
DocuMind-AI/
│
├── app.py
├── rag_pipeline.py
├── pdf_processor.py
├── text_chunking.py
├── embeddings.py
├── vector_store.py
├── requirements.txt
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/deepujaiswal487-del/DocuMind-AI/DocuMind-AI.git
cd DocuMind-AI
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows:

```powershell
.\venv\Scripts\Activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure Gemini API Key

Create a `.env` file in the project directory:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Get your API key from [Google AI Studio](https://aistudio.google.com/apikey).

### 6. Run the application

```bash
python -m streamlit run app.py
```

## 🔐 Security

- Never upload your `.env` file.
- Never expose your Gemini API key.
- Use deployment secrets when hosting the application.

## 🎯 Project Objective

The objective of DocuMind AI is to make information retrieval from PDF documents faster and easier through multilingual question answering and Retrieval-Augmented Generation.


*Built using Python, RAG, FAISS, Sentence Transformers and Google Gemini.*
