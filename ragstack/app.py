from langchain_astradb import AstraDBVectorStore
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.chat_models import ChatOllama
from langchain.schema import Document
from langchain.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser
from dotenv import load_dotenv
from datasets import load_dataset
import os

load_dotenv()

ASTRA_DB_API_ENDPOINT = os.getenv("ASTRA_DB_API_ENDPOINT")
ASTRA_DB_APPLICATION_TOKEN = os.getenv("ASTRA_DB_APPLICATION_TOKEN")

# embeddings
embedding = OllamaEmbeddings(model="nomic-embed-text")

# vector store
vstore = AstraDBVectorStore(
    collection_name="test",
    embedding=embedding,
    token=ASTRA_DB_APPLICATION_TOKEN,
    api_endpoint=ASTRA_DB_API_ENDPOINT,
)

# load dataset
philo_dataset = load_dataset("datastax/philosopher-quotes")["train"]

# convert to docs
docs = []
for entry in philo_dataset:
    metadata = {"author": entry["author"]}

    if entry.get("tags"):
        for tag in entry["tags"].split(";"):
            metadata[tag] = "y"

    docs.append(
        Document(
            page_content=entry["quote"],
            metadata=metadata
        )
    )

# OPTIONAL: prevent duplicate insert
if len(vstore.similarity_search("philosophy", k=1)) == 0:
    inserted_ids = vstore.add_documents(docs)
    print(f"Inserted {len(inserted_ids)} documents")
else:
    print("Documents already exist, skipping insertion")

# retriever
retriever = vstore.as_retriever(search_kwargs={"k": 3})

# format function
def format_docs(docs):
    return "\n\n".join([d.page_content for d in docs])

# prompt
prompt = ChatPromptTemplate.from_template("""
Answer ONLY using the context below.

Context:
{context}

Question:
{question}

Answer:
""")

# local LLM
model = ChatOllama(model="llama3")

# safer LCEL chain
chain = (
    {
        "context": retriever | format_docs,
        "question": lambda x: x
    }
    | prompt
    | model
    | StrOutputParser()
)

# test
print(chain.invoke("What is happiness according to philosophy?"))