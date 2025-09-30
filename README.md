AI-Powered Chat Assistant
A retrieval-augmented generation (RAG) system that combines semantic search with text generation to provide intelligent responses to user queries.

Overview
This project implements a question-answering system that:

Uses FAISS for efficient similarity search

Leverages sentence transformers for semantic embeddings

Employs Hugging Face models for text generation

Provides a Streamlit-based web interface

Project Structure
text
├── app.py                 # Main Streamlit application
├── kb_builder.py          # Knowledge base construction script
├── utils.py               # Utility functions and helpers
└── kb_data/              # Generated knowledge base files
    ├── kb.index          # FAISS index file
    └── kb_mapping.csv    # Question-answer mappings
Installation
Clone the repository:

bash
git clone <your-repo-url>
cd <project-directory>
Install required dependencies:

bash
pip install streamlit sentence-transformers faiss-cpu datasets transformers pandas numpy torch
For GPU support (optional):

bash
pip install faiss-gpu
Usage
1. Build the Knowledge Base
First, create the knowledge base from a dataset:

bash
python kb_builder.py --dataset "squad" --split "train" --max_rows 50000
Parameters:

--dataset: Hugging Face dataset name (default: "squad")

--split: Dataset split to use (default: "train")

--max_rows: Maximum number of rows to process (default: 50000)

--outdir: Output directory for KB files (default: "kb_data")

--embed_model: Embedding model name (default: "all-MiniLM-L6-v2")

--batch_size: Batch size for embedding computation (default: 64)

2. Run the Chat Application
Start the Streamlit web interface:

bash
streamlit run app.py
The application will open in your default browser at http://localhost:8501.

Features
Web Interface
Chat Interface: Interactive Q&A with the assistant

Settings Panel: Adjust retrieval and generation parameters

Conversation History: View past interactions

Retrieval Results: See the knowledge base snippets used for answers

Key Parameters
Top-k Retrieval: Number of most relevant passages to retrieve (1-20)

Generation Max Length: Maximum length of generated responses (50-512 tokens)

Generation Temperature: Controls randomness of output (0.0-1.0)

Configuration
Model Settings
Embedding Model: all-MiniLM-L6-v2 (configurable in utils.py)

Generation Model: google/flan-t5-base (configurable in app.py)

Knowledge Base
Default location: kb_data/

Supports any Hugging Face dataset with question-answer format

Automatic normalization of embeddings for cosine similarity

How It Works
Retrieval: User questions are embedded and matched against the knowledge base using FAISS

Context Building: Top-k relevant passages are combined into a context window

Generation: The language model generates answers based on the retrieved context

Response: The system provides answers with optional retrieval details

Supported Datasets
The system works with various Hugging Face datasets including:

SQuAD (Question Answering)

Any dataset with question/answer or query/context fields

Custom datasets in CSV format

Customization
Using Your Own Data
Modify kb_builder.py to load your custom dataset or CSV files:

python
def load_custom_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    # Preprocess your data here
    return df
Changing Models
Update the model names in the respective files:

Embedding model: Change emb_model_name in utils.py

Generation model: Change GEN_MODEL in app.py
