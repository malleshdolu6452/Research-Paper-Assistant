import os
from langchain.chat_models import init_chat_model
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_community.document_loaders import PyPDFLoader as PyPDF
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_tavily import TavilySearch
from dotenv import load_dotenv

load_dotenv()

GEMINI_KEY = os.getenv("GEMINI_API_KEY")

model=init_chat_model(
    model="google_genai:gemini-3.5-flash-lite",
    api_key=GEMINI_KEY,
)


file_path="./attention_is_all_you_need.pdf"
loader = PyPDF(
    file_path=file_path
)
docs=loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap  = 200,
)

split_docs=text_splitter.split_documents(docs)
#print(len(split_docs))

embedding_model=HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-mpnet-base-v2"
)
vector_store=Chroma(
    collection_name="research_paper_assistance",
    embedding_function=embedding_model,
    persist_directory="./rpa_chroma_db"
)

document_ids=vector_store.add_documents(split_docs)
sample = vector_store.get(limit=1, include=["embeddings", "documents"])
#print(sample)
#print(document_ids[:3])
#

@tool
def context_from_pdf(user_query: str,k: int =2) -> str:
    """Retrieve information from the Attention Is All You Need research paper."""
    retrieved_docs = vector_store.similarity_search(user_query, k=k)
    doc_context = ""
    for doc in retrieved_docs:
        doc_context += f"Metadata : {doc.metadata}"
        doc_context += f"Content : {doc.page_content}"
    return doc_context

tavily_search_tool = TavilySearch(
    max_results=5,
    search_depth="advanced",
    tavily_api_key=os.getenv('tavily_api_key')
)

system_prompt = """You are a helpful research assistant with access to two tools:

1. context_from_pdf: Use this to find information from the
   "Attention Is All You Need" research paper

2. TavilySearch: Use this to find current information
   not in the paper (recent events, updates, etc.)

Strategy:
- For questions about the paper content → use retrieve_from_pdf
- For questions about recent events or topics not in the paper → use TavilySearch
"""

user_query = "Compare the attention mechanism from the paper with recent improvements like Flash Attention, and tell me which approach would be better for my college project"

agent = create_agent(
    model=model,
    tools=[context_from_pdf, tavily_search_tool],
    system_prompt=system_prompt,
)




response = agent.invoke({
    "messages": [{"role": "user", "content": user_query}]
})
print(response["messages"][-1].content)