# 📄 Research Assistant Agent (RAG + Web Search)

An intelligent AI Research Assistant built with **LangChain**, **Google Gemini**, **ChromaDB**, and **Tavily Search**. This agent combines Retrieval-Augmented Generation (RAG) over local PDF research papers with real-time web search to answer technical questions, compare concepts, and provide up-to-date insights.

---

## ✨ Features

* **PDF Knowledge Retrieval (RAG):** Parses local PDF documents (`attention_is_all_you_need.pdf`), splits text into overlapping chunks, and stores dense vector embeddings in a persistent **ChromaDB** database.
* **Live Web Search:** Integrates **Tavily Search** (`advanced` depth) to fetch recent developments, benchmarks, and external context not found in the static research paper.
* **Agentic Tool Routing:** Uses LangChain's `create_agent` with **Gemini (`gemini-3.5-flash-lite`)** to dynamically decide when to query the local PDF vector store versus searching the web.
* **Local HuggingFace Embeddings:** Uses `sentence-transformers/all-mpnet-base-v2` to generate high-quality embeddings locally without extra API costs.

---

## 🛠️ Tech Stack

* **LLM:** Google Gemini (`google_genai:gemini-3.5-flash-lite`)
* **Framework:** LangChain (`langchain`, `langchain-community`, `langchain-text-splitters`)
* **Embeddings:** HuggingFace (`sentence-transformers/all-mpnet-base-v2`)
* **Vector Database:** ChromaDB (`langchain-chroma`)
* **Web Search:** Tavily API (`langchain-tavily`)
* **PDF Loader:** PyPDF (`pypdf`)

---

## 📂 Project Structure

```text
├── main.py                         # Main application script
├── attention_is_all_you_need.pdf   # Target research paper (add your PDF here)
├── rpa_chroma_db/                  # Auto-generated local Chroma vector database
├── .env                            # API keys (ignored by Git)
├── .gitignore                      # Git ignore rules
├── requirements.txt                # Project dependencies
└── README.md                       # Project documentation


1. Clone the Repository

bash
git clone https://github.com/malleshdolu6452/Research-Paper-Assistance.git
cd Research-Paper-Assistance


2. Create a Virtual Environment (Recommended)

bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate


3. Install Dependencies

bash
pip install langchain langchain-google-genai langchain-huggingface langchain-chroma langchain-community langchain-text-splitters langchain-tavily sentence-transformers pypdf python-dotenv


4. Configure Environment Variables

Create a .env file in the root directory and add your API keys:
env
GEMINI_API_KEY=your_google_gemini_api_key_here
tavily_api_key=your_tavily_api_key_here


5. Add the Research Paper

Place attention_is_all_you_need.pdf in the root folder of the project (or update file_path in your script to point to your desired PDF).

6. Run the Agent

bash
python main.py


🧠 How It Works

1. Document Ingestion: PyPDFLoader loads the PDF, and RecursiveCharacterTextSplitter breaks it into chunks (chunk_size=1000, chunk_overlap=200).
2. Vector Indexing: Chunks are embedded via all-mpnet-base-v2 and persisted locally in ./rpa_chroma_db.
3. Tool Execution:
	• context_from_pdf: Performs similarity search (k=2) on ChromaDB for questions regarding the paper's content.
	• TavilySearch: Queries the web (up to 5 results) for modern advancements (e.g., Flash Attention) or recent updates.
4. Synthesis: The Gemini agent synthesizes retrieved chunks and web results into a structured, context-aware response.

💡 Example Query

python
user_query = "Compare the attention mechanism from the paper with recent improvements like Flash Attention, and tell me which approach would be better for my college project"
Use code with caution.

🔒 Security Note

Ensure .env and rpa_chroma_db/ are added to your .gitignore file before pushing to GitHub so your API keys and local database files remain private.
