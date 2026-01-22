#!/usr/bin/env python3
"""
食谱RAG系统 - 交互式问答入口
基于LangGraph Agent，集成智能路由和PostgreSQL双层记忆存储
"""

import os
import sys
import uuid
import logging

from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 导入RAG模块
from rag import (
    RAGConfig,
    DEFAULT_CONFIG,
    GraphDataPreparationModule,
    GraphIndexModule,
    MilvusIndexConstructionModule,
    HybridRetrievalModule,
    GraphRAGRetriever,
    IntelligentQueryRouter,
    LLMAgentService,
)
from langchain.chat_models import init_chat_model


class RecipeRAGSystem:
    """
    食谱RAG系统
    
    集成：
    1. 数据准备（从Neo4j加载图数据）
    2. 索引构建（Milvus向量索引 + 图索引）
    3. 智能查询路由（传统检索 vs 图RAG）
    4. LangGraph Agent（带短期和长期记忆）
    """
    
    def __init__(self, config: RAGConfig = None):
        self.config = config or DEFAULT_CONFIG
        
        # 验证配置
        if not self.config.validate():
            raise ValueError("配置验证失败，请检查环境变量")
        
        # 模块实例
        self.data_module = None
        self.graph_index = None
        self.milvus_module = None
        self.hybrid_retriever = None
        self.graph_retriever = None
        self.query_router = None
        self.agent_service = None
        
        # 会话信息
        self.session_id = None
        self.user_id = None
        
        # LLM客户端
        self.llm_client = None
    
    def initialize(self):
        """初始化系统所有组件"""
        print("=" * 60)
        print("🍽️  食谱RAG系统 - 初始化中...")
        print("=" * 60)
        
        # 1. 初始化LLM客户端
        print("\n⏳ 初始化LLM客户端...")
        self.llm_client = init_chat_model(
            model=self.config.llm_model,
            api_key=self.config.llm_api_key,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens
        )
        print(f"✓ LLM客户端初始化完成: {self.config.llm_model}")
        
        # 2. 初始化数据模块（从Neo4j加载）
        print("\n⏳ 初始化数据模块（连接Neo4j）...")
        try:
            self.data_module = GraphDataPreparationModule(
                neo4j_uri=self.config.neo4j_uri,
                neo4j_user=self.config.neo4j_user,
                neo4j_password=self.config.neo4j_password,
                database=self.config.neo4j_database
            )
            self.data_module.load_graph_data()
            documents = self.data_module.build_recipe_documents()
            chunks = self.data_module.chunk_documents()
            print(f"✓ 数据加载完成: {len(documents)} 个文档, {len(chunks)} 个文本块")
        except Exception as e:
            logger.warning(f"Neo4j数据加载失败: {e}")
            self.data_module = None
            chunks = []
            print(f"⚠️ 数据模块未启用: {e}")
        
        # 3. 初始化Milvus索引模块
        print("\n⏳ 初始化Milvus向量索引...")
        try:
            self.milvus_module = MilvusIndexConstructionModule(
                host=self.config.milvus_host,
                port=self.config.milvus_port,
                collection_name=self.config.milvus_collection,
                dimension=self.config.embedding_dimension,
                model_name=self.config.embedding_model
            )
            
            # 检查集合是否存在并尝试加载
            if self.milvus_module.has_collection():
                if self.milvus_module.load_collection():
                    print("✓ Milvus集合加载成功")
                elif chunks:
                    # 加载失败，尝试重建
                    print("⚠️ 集合加载失败，尝试重建...")
                    self.milvus_module.build_vector_index(chunks)
                    print("✓ Milvus向量索引重建完成")
            elif chunks:
                self.milvus_module.build_vector_index(chunks)
                print("✓ Milvus向量索引构建完成")
            else:
                print("⚠️ 无数据可索引")
        except Exception as e:
            logger.warning(f"Milvus初始化失败: {e}")
            self.milvus_module = None
            print(f"⚠️ Milvus未启用: {e}")
        
        # 4. 初始化图索引模块
        print("\n⏳ 初始化图索引...")
        try:
            self.graph_index = GraphIndexModule(
                config=self.config,
                llm_client=self.llm_client
            )
            print("✓ 图索引模块初始化完成")
        except Exception as e:
            logger.warning(f"图索引初始化失败: {e}")
            self.graph_index = None
            print(f"⚠️ 图索引未启用: {e}")
        
        # 5. 初始化混合检索模块
        print("\n⏳ 初始化混合检索模块...")
        try:
            self.hybrid_retriever = HybridRetrievalModule(
                config=self.config,
                milvus_module=self.milvus_module,
                data_module=self.data_module,
                llm_client=self.llm_client
            )
            if chunks:
                self.hybrid_retriever.initialize(chunks)
            print("✓ 混合检索模块初始化完成")
        except Exception as e:
            logger.warning(f"混合检索初始化失败: {e}")
            self.hybrid_retriever = None
            print(f"⚠️ 混合检索未启用: {e}")
        
        # 6. 初始化图RAG检索模块
        print("\n⏳ 初始化图RAG检索模块...")
        try:
            self.graph_retriever = GraphRAGRetriever(
                config=self.config,
                llm_client=self.llm_client
            )
            self.graph_retriever.initialize()
            print("✓ 图RAG检索模块初始化完成")
        except Exception as e:
            logger.warning(f"图RAG初始化失败: {e}")
            self.graph_retriever = None
            print(f"⚠️ 图RAG未启用: {e}")
        
        # 7. 初始化智能查询路由器
        print("\n⏳ 初始化智能查询路由器...")
        if self.hybrid_retriever or self.graph_retriever:
            self.query_router = IntelligentQueryRouter(
                llm_client=self.llm_client,
                traditional_retriever=self.hybrid_retriever,
                graph_retriever=self.graph_retriever,
                config=self.config
            )
            print("✓ 智能查询路由器初始化完成")
        else:
            print("⚠️ 智能路由器未启用（缺少检索模块）")
        
        # 8. 初始化LLM Agent服务
        print("\n⏳ 初始化LLM Agent服务...")
        self.agent_service = LLMAgentService(
            model_name=self.config.llm_model,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            db_uri=self.config.postgres_uri,
            query_router=self.query_router
        )
        
        # 构建Agent
        self.agent_service.build_agent()
        print("✓ LLM Agent服务初始化完成")
        
        # 9. 显示统计信息
        print("\n" + "=" * 60)
        print("📊 系统状态")
        print("=" * 60)
        print(f"  🧠 LLM模型: {self.config.llm_model}")
        print(f"  📦 Milvus: {'✓ 已启用' if self.milvus_module else '✗ 未启用'}")
        print(f"  🔗 Neo4j: {'✓ 已连接' if self.data_module else '✗ 未连接'}")
        print(f"  🔀 智能路由: {'✓ 已启用' if self.query_router else '✗ 未启用'}")
        print(f"  💾 PostgreSQL记忆: ✓ 已启用")
        
        if self.data_module:
            try:
                stats = self.data_module.get_statistics()
                print(f"\n📚 知识库统计:")
                print(f"  📄 文档数: {stats.get('document_count', 'N/A')}")
                print(f"  📝 文本块: {stats.get('chunk_count', 'N/A')}")
            except:
                pass
        
        print("\n✅ 系统初始化完成！")
    
    def ask(self, query: str, stream: bool = True) -> str:
        """
        提问并获取回答
        
        参数:
            query: 用户问题
            stream: 是否流式输出
            
        返回:
            助手回答
        """
        if not self.agent_service:
            raise ValueError("系统未初始化，请先调用initialize()")
        
        if stream:
            full_response = ""
            for chunk in self.agent_service.generate_answer_stream(
                query=query,
                thread_id=self.session_id,
                user_id=self.user_id
            ):
                print(chunk, end="", flush=True)
                full_response += chunk
            print()
            return full_response
        else:
            result = self.agent_service.generate_answer(
                query=query,
                thread_id=self.session_id,
                user_id=self.user_id
            )
            return result["response"]
    
    def run_interactive(self):
        """运行交互式问答"""
        self.session_id = f"session-{uuid.uuid4().hex[:8]}"
        self.user_id = os.getenv("RAG_USER_ID", "default_user")
        
        print("\n" + "=" * 60)
        print("🍽️  食谱RAG系统 - 交互式问答")
        print("=" * 60)
        print(f"🆔 会话ID: {self.session_id}")
        print(f"👤 用户ID: {self.user_id}")
        print("\n📝 输入命令:")
        print("  • 直接输入问题进行问答")
        print("  • 输入 '新会话' 开始新的对话")
        print("  • 输入 '查看记忆' 查看已存储的偏好")
        print("  • 输入 '清空记忆' 清空偏好记录")
        print("  • 输入 '退出' 或按 Ctrl+C 结束")
        print("=" * 60)
        
        while True:
            try:
                user_input = input("\n💬 您: ").strip()
                
                if not user_input:
                    continue
                
                # 处理特殊命令
                if user_input.lower() in ['退出', 'quit', 'exit', 'q']:
                    print("\n👋 感谢使用食谱RAG系统，再见！")
                    break
                
                if user_input.lower() in ['新会话', 'new', 'reset']:
                    self.session_id = f"session-{uuid.uuid4().hex[:8]}"
                    print(f"\n🆕 已开始新会话: {self.session_id}")
                    continue
                
                if user_input.lower() in ['查看记忆', 'memories', 'mem']:
                    memories = self.agent_service.retrieve_user_memories(
                        user_id=self.user_id,
                        limit=10
                    )
                    if memories:
                        print("\n📚 已存储的用户偏好:")
                        for i, mem in enumerate(memories, 1):
                            print(f"  {i}. {mem['data']}")
                    else:
                        print("\n📭 暂无存储的偏好记录")
                    continue
                
                if user_input.lower() in ['清空记忆', 'clear', 'clearmem']:
                    self.agent_service.clear_user_memories(self.user_id)
                    print("\n🗑️ 已清空所有偏好记录")
                    continue
                
                # 正常问答
                print("\n🤖 助手: ", end="", flush=True)
                self.ask(user_input, stream=True)
                
            except KeyboardInterrupt:
                print("\n\n👋 感谢使用食谱RAG系统，再见！")
                break
            except Exception as e:
                logger.error(f"处理问题时出错: {e}")
                print(f"\n❌ 处理出错: {e}")
    
    def close(self):
        """关闭系统资源"""
        if self.hybrid_retriever:
            try:
                self.hybrid_retriever.close()
            except:
                pass
        if self.data_module:
            try:
                self.data_module.close()
            except:
                pass
        print("✓ 系统资源已释放")


def main():
    """主函数入口"""
    print("""
    ╔═══════════════════════════════════════════════════════════╗
    ║                                                           ║
    ║         🍳 食谱RAG智能问答系统 v2.0 🍳                    ║
    ║                                                           ║
    ║   基于LangGraph Agent + PostgreSQL双层记忆存储            ║
    ║   支持智能路由、图RAG检索、自动偏好提取                   ║
    ║                                                           ║
    ╚═══════════════════════════════════════════════════════════╝
    """)
    
    try:
        system = RecipeRAGSystem(DEFAULT_CONFIG)
        system.initialize()
        system.run_interactive()
        system.close()
        
    except KeyboardInterrupt:
        print("\n\n👋 程序已中断")
    except Exception as e:
        logger.error(f"系统运行出错: {e}")
        print(f"\n❌ 系统错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
