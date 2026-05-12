from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.core import Settings

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

print("Загружаю документы завода...")
Settings.llm = Ollama(model="mistral", request_timeout=300.0)
Settings.embed_model = OllamaEmbedding(model_name="mistral")
documents = SimpleDirectoryReader("./docs").load_data()
index = VectorStoreIndex.from_documents(documents)
query_engine = index.as_query_engine(
    response_mode="compact",
    text_qa_template=__import__('llama_index.core', fromlist=['PromptTemplate']).PromptTemplate(
        "Ты помощник цементного завода. Отвечай ТОЛЬКО на русском языке.\n"
        "Используй только информацию из документа ниже.\n"
        "Документ: {context_str}\n"
        "Вопрос: {query_str}\n"
        "Ответ на русском:"
    )
)
print("✅ API готов!")

class Question(BaseModel):
    text: str

@app.post("/chat")
async def chat(question: Question):
    response = query_engine.query(question.text)
    return {"answer": str(response)}

@app.get("/health")
async def health():
    return {"status": "ok"}
