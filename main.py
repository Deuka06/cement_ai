from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.core import Settings

# Подключаем нашу локальную модель
Settings.llm = Ollama(model="mistral", request_timeout=300.0)
Settings.embed_model = OllamaEmbedding(model_name="mistral")

print("Загружаю документы завода...")
documents = SimpleDirectoryReader("./docs").load_data()

print("ИИ изучает документы...")
index = VectorStoreIndex.from_documents(documents)

query_engine = index.as_query_engine()

print("\n✅ Готово! Задавай вопросы про завод (напиши 'выход' для остановки)\n")

while True:
    question = input("Твой вопрос: ")
    if question.lower() == "выход":
        break
    response = query_engine.query(question)
    print(f"\nОтвет: {response}\n")
