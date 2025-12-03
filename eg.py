from google import genai
from google.genai import types
from cred import api_key

#pdf loader
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import os

# STEP 1: Set the environment variable
os.environ["GEMINI_API_KEY"] = api_key


# client = genai.Client(api_key = api_key) 

loader = PyPDFLoader("Dummy_data.pdf")
data = loader.load()

## splitting the data into smaller chunks
text_splitter = RecursiveCharacterTextSplitter(chunk_size = 100, chunk_overlap = 20)
docs = text_splitter.split_documents(data)

# STEP 2: Pass the API key explicitly
# This should force the LangChain integration to use the key.
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    api_key=api_key
)

vector = embeddings.embed_query("hello")
print(vector[:5])