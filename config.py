OLLAMA_URL = "http://localhost:11434/v1"
CHAT_MODEL = "gpt-oss:20b"
JUDGE_MODEL = "qwen2.5:7b"
EMBED_MODEL = "bge-m3"


DB_PATH = "./chroma_db"
COLLECTION = "it_docs"

CHUNK_WORDS = 40
CHUNK_OVERLAP = 8
TOP_K = 3
MIN_SCORE = 0.5
GROUNDING_MIN = 0.5
INJECTION_MARGIN = 0.0    # above 0 = closer to known attacks than to normal questions