"""
RAG系统配置模块
包含所有模块所需的配置参数
"""

import os
from dataclasses import dataclass, field
from typing import Optional

from dotenv import load_dotenv

load_dotenv()


@dataclass
class RAGConfig:
    """RAG系统统一配置"""
    
    # ========================
    # LLM配置
    # ========================
    llm_model: str = "deepseek-chat"
    llm_api_key: str = field(default_factory=lambda: os.getenv("LLM_API_KEY", ""))
    temperature: float = 0.1
    max_tokens: int = 2048
    
    # ========================
    # PostgreSQL配置（记忆存储）
    # ========================
    postgres_uri: str = field(default_factory=lambda: os.getenv("POSTGRES_URI", ""))
    
    # ========================
    # Neo4j配置（知识图谱）
    # ========================
    neo4j_uri: str = field(default_factory=lambda: os.getenv("NEO4J_URI", "bolt://localhost:7687"))
    neo4j_user: str = field(default_factory=lambda: os.getenv("NEO4J_USER", "neo4j"))
    neo4j_password: str = field(default_factory=lambda: os.getenv("NEO4J_PASSWORD", ""))
    neo4j_database: str = field(default_factory=lambda: os.getenv("NEO4J_DATABASE", "neo4j"))
    
    # ========================
    # Milvus配置（向量存储）
    # ========================
    milvus_host: str = field(default_factory=lambda: os.getenv("MILVUS_HOST", "localhost"))
    milvus_port: int = field(default_factory=lambda: int(os.getenv("MILVUS_PORT", "19530")))
    milvus_collection: str = "cooking_knowledge"
    
    # ========================
    # Embedding配置
    # ========================
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    embedding_dimension: int = 512
    
    # ========================
    # 检索配置
    # ========================
    top_k: int = 5
    
    def validate(self) -> bool:
        """验证必需的配置项"""
        errors = []
        
        if not self.llm_api_key:
            errors.append("LLM_API_KEY未配置")
        
        if not self.postgres_uri:
            errors.append("POSTGRES_URI未配置")
        
        if errors:
            for error in errors:
                print(f"❌ 配置错误: {error}")
            return False
        
        return True


# 默认配置实例
DEFAULT_CONFIG = RAGConfig()
