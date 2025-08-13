from langchain_huggingface import HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA


load_dotenv()
import os
sec_key = os.getenv("HUGGINGFACE_API_KEY")
repo_id = "deepseek-ai/DeepSeek-R1"
llm = HuggingFaceEndpoint(repo_id=repo_id, temperature=0.5,max_new_tokens=256)
pdf_path="/home/tanvir/DEV/LangChain/PDF/ml.pdf"
loader = PyPDFLoader(pdf_path)

transcript = loader.load_and_split()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=150)
docs = text_splitter.split_documents(transcript)
#
embeddings = HuggingFaceEmbeddings(model_name = "sentence-transformers/all-MiniLM-L6-v2")
# Save the FAISS index
faiss_index_path = "faiss_index"
# if not os.path.exists(faiss_index_path):
#     db = FAISS.from_documents(docs, embeddings)
#     db.save_local(faiss_index_path)
# else:
db = FAISS.load_local(faiss_index_path, embeddings, allow_dangerous_deserialization=True)

# Create a retriever
retriever = db.as_retriever()

# Define the QA Chain
qa = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="refine",  # Options: 'stuff', 'map_reduce', 'map_rerank'
    retriever=retriever,
)

# Query
query = "Why Machine Learning?"
result = qa.invoke(query)
print(result['result'])