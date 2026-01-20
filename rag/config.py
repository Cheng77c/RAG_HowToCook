from dataclasses import dataclass, field
import os

@dataclass
class RAGConfig:
    data_path: str = "./data"
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    index_save_path: str = "./faiss_index"
    llm_model: str = "deepseek-chat"
    temperature: float = 0.1
    max_tokens: int = 2048
    top_k: int = 3

DEFAULT_CONFIG = RAGConfig()
