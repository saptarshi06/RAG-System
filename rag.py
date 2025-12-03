from langchain_community.document_loaders import PyPDFLoader
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

# You will be prompted for your HF key, which will then be saved locally
loader = PyPDFLoader("Dummy_data.pdf")
data = loader.load()


# split data
text_splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
docs = text_splitter.split_documents(data)



#from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
load_dotenv() 
#embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
#vector = embeddings.embed_query("hello, world!")
#vector[:5]


from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")
vector = model.encode("hello world")
#print(vector[:5])
#till this point, it worked

model = SentenceTransformer("all-MiniLM-L6-v2")

class STEmbeddings:
    """Wrapper so Chroma can use SentenceTransformer locally."""
    def __init__(self, model):
        self.model = model

    def embed_documents(self, texts):
        return self.model.encode(texts).tolist()

    def embed_query(self, text):
        return self.model.encode([text])[0].tolist()

embedder = STEmbeddings(model)

#vector database
vectorstore = Chroma.from_documents(
    docs,
    embedder,
    persist_directory="ragembedDB"
)


retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)

retrieved_docs = retriever.invoke("list of face wash")
print(retrieved_docs)


##Chatbot
# from transformers import AutoTokenizer, AutoModelForCausalLM
# import torch

# # Load small offline LLM
# MODEL_NAME = "microsoft/Phi-2"
# tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
# llm_model = AutoModelForCausalLM.from_pretrained(
#     MODEL_NAME,
#     device_map="auto",
#     torch_dtype=torch.float32
# )

# # Higher authority info
# HUMAN_CONTACT = "For offers, returns, or similar inquiries, please contact +91-9876543210."

# # Function to handle queries
# def rag_chat(query):
#     # Check for questions that require human intervention
#     keywords = ["offer", "return", "refund", "exchange", "promotion"]
#     if any(k in query.lower() for k in keywords):
#         return HUMAN_CONTACT

#     # Retrieve relevant documents
#     docs = retriever.get_relevant_documents(query)
#     context = "\n".join([doc.page_content for doc in docs])

#     # Build prompt for LLM
#     prompt = f"""
# Use ONLY the following context to answer the user's question.
# If the context is irrelevant, reply: 'No relevant info found.'

# Context:
# {context}

# Question: {query}

# Answer:
# """

#     input_ids = tokenizer(prompt, return_tensors="pt").to(llm_model.device).input_ids
#     output_ids = llm_model.generate(
#         input_ids,
#         max_new_tokens=150,
#         temperature=0.2,
#         repetition_penalty=1.1
#     )
#     decoded = tokenizer.decode(output_ids[0], skip_special_tokens=True)
#     return decoded.split("Answer:")[-1].strip()

# # CLI chatbot loop
# def main():
#     print("Product Chatbot — type 'exit' to quit.\n")
#     while True:
#         query = input("You: ").strip()
#         if query.lower() in ["exit", "quit"]:
#             print("Exiting.")
#             break
#         answer = rag_chat(query)
#         print("Assistant:", answer, "\n")

# if __name__ == "__main__":
#     main()