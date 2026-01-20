import os
import sys
import logging
import uuid
from pathlib import Path
from typing import List

# 添加模块路径
sys.path.append(str(Path(__file__).parent))

from dotenv import load_dotenv
from rag import (
    DataPreparationModule,
    IndexConstructionModule,
    RetrievalOptimizationModule,
    GenerationIntegrationModule,
    DEFAULT_CONFIG,
    RAGConfig
)


load_dotenv()


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)



class RecipeRAGSystem:
    def __init__(self, config: RAGConfig):
        self.config = config
        self.data_module = None
        self.index_module = None
        self.retrieval_module = None
        self.generation_module = None
        self.session_id = None

        if not Path(self.config.data_path).exists():
            raise ValueError(f"Data directory {self.config.data_path} does not exist.")
        
        if not os.getenv("LLM_API_KEY"):
            raise ValueError("LLM_API_KEY not found in environment variables.")
    

    def initialize_system(self):
        # 1.初始化数据准备模块
        self.data_module = DataPreparationModule(self.config.data_path)

        # 2.初始化索引构建模块
        self.index_module = IndexConstructionModule(self.config.embedding_model, self.config.index_save_path)

        # 3.初始化生成集成模块
        self.generation_module = GenerationIntegrationModule(
            self.config.llm_model, 
            self.config.temperature, 
            self.config.max_tokens, 
            self.config.top_k
        )

        print("System initialized successfully.")

    def build_knowledge_base(self):
        try:
            vectorstore = self.index_module.load_index()
            print("Knowledge base built successfully.")
        except Exception as e:
            print(f"Failed to load knowledge base: {str(e)}")
            vectorstore = None


        if vectorstore is not None:
            self.data_module.load_documents()
            chunks = self.data_module.chunk_documents()
        else:
            self.data_module.load_documents()
            chunks = self.data_module.chunk_documents()
            vectorstore = self.index_module.build_vector_index(chunks)
            self.index_module.save_index()

        
        self.retrieval_module = RetrievalOptimizationModule(vectorstore, chunks)
        self.generation_module.retrieval_module=self.retrieval_module
        self.generation_module.data_module=self.data_module
        
    
        stats = self.data_module.get_statistics()
        print(f"\n知识库统计")
        print(f"文档总数: {stats['total_documents']}")        
        print(f"文本块数: {stats['total_chunks']}")
        print(f"菜品分类: {stats['category_stats']}")
        print(f"难度分布: {stats['difficulty_stats']}")

        print("\n知识库构建完成，可以开始对话了。")

    
    def ask_question(self, query: str, stream: bool = False):
        if not all([self.retrieval_module, self.generation_module]):
            raise ValueError("Retrieval module and generation module must be initialized before asking questions.")
        
        if stream:
            return self.generation_module.generate_answer_stream(query, thread_id=self.session_id)
        else:
            return self.generation_module.generate_answer(query, thread_id=self.session_id)

    def run_interactive(self):
        print("=" * 60)
        print("🍽️  食谱RAG系统 - 交互式问答")
        print("=" * 60)
        
        self.initialize_system()
        self.build_knowledge_base()
        
        # 构建 Agent（在 retrieval_module 和 data_module 设置后）
        self.generation_module._build_agent()
        
        self.session_id = str(uuid.uuid4())[:8]
        print(f"\n🆔 当前会话ID: {self.session_id}")
        print("交互式问答 (输入'退出'结束, 输入'新会话'开始新对话):")
        
        while True:
            try:
                user_input = input("\n您的问题: ").strip()
                if user_input.lower() in ['退出', 'quit', 'exit', '']:
                    break
                
                if user_input.lower() in ['新会话', 'new', 'reset']:
                    self.session_id = str(uuid.uuid4())[:8]
                    print(f"\n🆕 已开始新会话，会话ID: {self.session_id}")
                    continue
                
                print("\n回答:")
                for chunk in self.ask_question(user_input, stream=True):
                    print(chunk, end="", flush=True)
                print("\n")
                
            except KeyboardInterrupt:
                break
            except Exception as e:
                logger.error(f"Error: {e}")
                print(f"处理问题时出错: {e}")
        
        print("\n感谢使用食谱RAG系统！")


def main():
    try:
        rag_system = RecipeRAGSystem(DEFAULT_CONFIG)
        rag_system.run_interactive()
    except Exception as e:
        logger.error(f"系统运行出错: {e}")
        print(f"系统错误: {e}")


if __name__ == "__main__":
    main()