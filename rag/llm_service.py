"""
LLM Agent服务模块
使用LangGraph构建Agent，集成PostgreSQL双层内存存储
- 短期记忆: PostgresSaver checkpointer (会话历史)
- 长期记忆: PostgresStore (用户偏好、事实)
- 智能路由: 作为Graph节点，自动选择检索策略
"""

import os
import logging
import uuid
from typing import List, Generator, Dict, Any, Optional, Annotated, Sequence, Literal

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.documents import Document
from langchain_core.runnables import RunnableConfig
from langchain.chat_models import init_chat_model
from typing_extensions import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.store.postgres import PostgresStore
from langgraph.store.base import BaseStore

from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)


# ============================================================
# 自定义Agent State（扩展MessagesState）
# ============================================================

class AgentState(TypedDict):
    """
    Agent状态定义
    
    包含：
    - messages: 对话历史（自动合并，通过add_messages reducer）
    - documents: 检索到的文档列表
    - route_analysis: 路由分析结果
    
    注意：不需要单独的query字段，直接从messages[-1]获取即可
    """
    messages: Annotated[Sequence[BaseMessage], add_messages]
    documents: List[Document]
    route_analysis: Optional[Dict[str, Any]]


# ============================================================
# LLM Agent服务类
# ============================================================

class LLMAgentService:
    """
    基于LangGraph的Agent服务
    
    Graph流程：
    START -> router_node -> generator_node -> memory_extractor_node -> END
    
    功能：
    1. 智能路由：封装为节点，根据查询特点选择检索策略
    2. 短期记忆：PostgresSaver，会话级对话历史
    3. 长期记忆：PostgresStore，跨会话用户偏好（自动提取存储）
    4. 流式生成：支持token级流式输出
    """
    
    def __init__(
        self,
        model_name: str = "deepseek-chat",
        temperature: float = 0.1,
        max_tokens: int = 2048,
        db_uri: str = None,
        query_router = None  # IntelligentQueryRouter实例
    ):
        """
        初始化Agent服务
        
        参数:
            model_name: LLM模型名称
            temperature: 温度参数
            max_tokens: 最大token数
            db_uri: PostgreSQL连接URI
            query_router: 智能查询路由器实例（可选，用于封装为节点）
        """
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.db_uri = db_uri or os.getenv("POSTGRES_URI")
        self.query_router = query_router
        
        if not self.db_uri:
            raise ValueError("POSTGRES_URI未在环境变量中配置")
        
        self.llm = None
        self.agent = None
        self.checkpointer = None
        self.store = None
        
        self._setup_llm()
    
    def _setup_llm(self):
        """初始化LLM模型"""
        api_key = os.getenv("LLM_API_KEY")
        if not api_key:
            raise ValueError("LLM_API_KEY未在环境变量中找到")
        
        self.llm = init_chat_model(
            model=self.model_name,
            api_key=api_key,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        logger.info(f"✓ LLM初始化完成: {self.model_name}")
    
    def set_query_router(self, query_router):
        """
        设置智能查询路由器
        
        参数:
            query_router: IntelligentQueryRouter实例
        """
        self.query_router = query_router
        logger.info("✓ 查询路由器已设置")
    
    def setup_database(self):
        """初始化数据库表结构"""
        try:
            with PostgresSaver.from_conn_string(self.db_uri) as checkpointer:
                checkpointer.setup()
                logger.info("✓ Checkpointer表初始化完成")
            
            with PostgresStore.from_conn_string(self.db_uri) as store:
                store.setup()
                logger.info("✓ Store表初始化完成")
            
            print("✅ 数据库表结构初始化成功！")
        except Exception as e:
            logger.error(f"数据库初始化失败: {e}")
            raise
    
    def build_agent(self):
        """
        构建LangGraph Agent

        Graph结构：
        START
          ↓
        router_node (智能路由 + 检索)
          ↓
        generator_node (生成回答)
          ↓
        memory_extractor_node (自动提取并存储用户偏好)
          ↓
        END
        """
        try:
            # 初始化checkpointer和store（使用连接池）
            from psycopg_pool import ConnectionPool

            self._checkpointer_pool = ConnectionPool(conninfo=self.db_uri)
            self._store_pool = ConnectionPool(conninfo=self.db_uri)

            self.checkpointer = PostgresSaver(self._checkpointer_pool)
            self.store = PostgresStore(self._store_pool)

            # 初始化表结构
            self.checkpointer.setup()
            self.store.setup()

            logger.info("✓ PostgreSQL连接已建立")
            
            # 构建StateGraph
            workflow = StateGraph(AgentState)
            
            # ============================================================
            # 节点1：路由节点（智能路由 + 检索）
            # ============================================================
            def router_node(state: AgentState, config: RunnableConfig) -> Dict:
                """
                路由节点：分析查询并执行检索
                
                职责：
                1. 从messages[-1]获取用户查询
                2. 调用IntelligentQueryRouter分析查询
                3. 根据路由结果执行相应的检索策略
                4. 将documents和route_analysis存入state
                """
                # 从messages获取最后一条用户消息作为query
                query = ""
                messages = state.get("messages", [])
                for msg in reversed(messages):
                    if isinstance(msg, HumanMessage):
                        query = msg.content
                        break
                
                documents = []
                route_analysis = None
                
                if self.query_router and query:
                    try:
                        # 调用智能路由器进行检索
                        documents, analysis = self.query_router.route_query(query, top_k=5)
                        
                        # 将QueryAnalysis转换为dict存储
                        route_analysis = {
                            "query_complexity": analysis.query_complexity,
                            "relationship_intensity": analysis.relationship_intensity,
                            "reasoning_required": analysis.reasoning_required,
                            "entity_count": analysis.entity_count,
                            "recommended_strategy": analysis.recommended_strategy.value,
                            "confidence": analysis.confidence,
                            "reasoning": analysis.reasoning
                        }
                        
                        logger.info(f"路由完成: 策略={analysis.recommended_strategy.value}, "
                                   f"置信度={analysis.confidence:.2f}, "
                                   f"文档数={len(documents)}")
                    except Exception as e:
                        logger.error(f"路由/检索失败: {e}")
                        route_analysis = {"error": str(e)}
                else:
                    logger.warning("路由器未设置或查询为空，跳过检索")
                
                return {
                    "documents": documents,
                    "route_analysis": route_analysis
                }
            
            # ============================================================
            # 节点2：生成节点（LLM生成回答）
            # ============================================================
            def generator_node(state: AgentState, config: RunnableConfig, *, store: BaseStore) -> Dict:
                """
                生成节点：基于检索结果和记忆生成回答
                
                职责：
                1. 从state中获取documents和route_analysis
                2. 从store中检索长期记忆
                3. 构建系统提示（注入上下文和记忆）
                4. 调用LLM生成回答
                """
                user_id = config.get("configurable", {}).get("user_id", "default")
                documents = state.get("documents", [])
                route_analysis = state.get("route_analysis")
                
                # 从messages获取最后一条用户消息用于长期记忆检索
                query = ""
                messages = state.get("messages", [])
                for msg in reversed(messages):
                    if isinstance(msg, HumanMessage):
                        query = msg.content
                        break
                
                # 1. 从长期记忆中检索相关信息
                memory_context = ""
                try:
                    memories = store.search(
                        ("memories", user_id),
                        query=query,
                        limit=3
                    )
                    if memories:
                        memory_context = "\n\n用户偏好：\n" + "\n".join([
                            f"- {m.value.get('data', '')}" for m in memories
                        ])
                except Exception as e:
                    logger.warning(f"检索长期记忆失败: {e}")
                
                # 2. 构建文档上下文
                document_context = ""
                if documents:
                    document_context = "\n\n检索到的相关信息：\n" + self._build_context(documents)
                
                # 3. 构建路由信息（可选，用于调试）
                route_info = ""
                if route_analysis and "recommended_strategy" in route_analysis:
                    route_info = f"\n[路由策略: {route_analysis['recommended_strategy']}]"
                
                # 4. 构建系统提示
                system_prompt = f"""你是一位专业的烹饪助手。请基于以下信息回答用户的问题。
{memory_context}
{document_context}

请提供准确、实用的回答。根据问题的性质：
- 如果是询问多个菜品，请提供清晰的列表
- 如果是询问具体制作方法，请提供详细步骤
- 如果是一般性咨询，请提供综合性回答
- 如果用户提到个人偏好，请记住并在未来回答中考虑
"""
                
                # 5. 调用LLM生成回答
                messages_with_system = [
                    SystemMessage(content=system_prompt)
                ] + list(state["messages"])
                
                response = self.llm.invoke(messages_with_system)
                
                return {"messages": [response]}
            
            # ============================================================
            # 节点3：记忆提取节点（自动存储用户偏好）
            # ============================================================
            def memory_extractor_node(state: AgentState, config: RunnableConfig, *, store: BaseStore) -> Dict:
                """
                记忆提取节点：分析对话，自动提取并存储用户偏好
                
                职责：
                1. 分析用户消息，提取偏好信息（口味、过敏原、饮食习惯等）
                2. 调用store存储提取到的偏好
                3. 不修改messages，只做存储操作
                """
                user_id = config.get("configurable", {}).get("user_id", "default")
                messages = state.get("messages", [])
                
                # 获取最后一轮对话（用户问题 + AI回答）
                user_query = ""
                ai_response = ""
                for msg in reversed(messages):
                    if isinstance(msg, AIMessage) and not ai_response:
                        ai_response = msg.content
                    elif isinstance(msg, HumanMessage) and not user_query:
                        user_query = msg.content
                    if user_query and ai_response:
                        break
                
                if not user_query:
                    return {}  # 无用户消息，跳过
                
                # 使用LLM提取用户偏好
                extraction_prompt = f"""分析以下用户消息，提取其中明确表达的个人偏好信息。

用户消息: "{user_query}"

请识别以下类型的偏好（如果存在）：
- 口味偏好（如：不吃辣、喜欢甜的、偏爱清淡）
- 饮食限制（如：素食、不吃猪肉、海鲜过敏）
- 食材偏好（如：喜欢吃鸡肉、不喜欢香菜）
- 烹饪方式偏好（如：喜欢蒸的、不喜欢油炸）
- 其他相关偏好

输出格式要求：
- 如果发现偏好，每行输出一条偏好，格式为：偏好类型: 具体内容
- 如果没有发现任何偏好，只输出：无
- 不要输出任何其他内容

示例输出：
口味偏好: 不能吃辣
饮食限制: 素食主义者
"""
                
                try:
                    extraction_result = self.llm.invoke([
                        SystemMessage(content="你是一个偏好提取助手，只输出提取结果，不做任何解释。"),
                        HumanMessage(content=extraction_prompt)
                    ])
                    
                    extracted_text = extraction_result.content.strip()
                    
                    # 解析提取结果
                    if extracted_text and extracted_text != "无":
                        preferences = []
                        for line in extracted_text.split("\n"):
                            line = line.strip()
                            if line and ":" in line:
                                preferences.append(line)
                        
                        # 存储每条偏好
                        for pref in preferences:
                            try:
                                memory_key = f"pref_{uuid.uuid4().hex[:8]}"
                                store.put(
                                    namespace=("memories", user_id),
                                    key=memory_key,
                                    value={"data": pref}
                                )
                                logger.info(f"✓ 自动存储用户偏好: {pref}")
                            except Exception as e:
                                logger.warning(f"存储偏好失败: {e}")
                        
                        if preferences:
                            logger.info(f"✓ 共提取并存储 {len(preferences)} 条用户偏好")
                    
                except Exception as e:
                    logger.warning(f"偏好提取失败: {e}")
                
                # 不修改state，只做存储操作
                return {}
            
            # ============================================================
            # 构建Graph
            # ============================================================
            workflow.add_node("router", router_node)
            workflow.add_node("generator", generator_node)
            workflow.add_node("memory_extractor", memory_extractor_node)
            
            workflow.add_edge(START, "router")
            workflow.add_edge("router", "generator")
            workflow.add_edge("generator", "memory_extractor")
            workflow.add_edge("memory_extractor", END)
            
            # 编译graph
            self.agent = workflow.compile(
                checkpointer=self.checkpointer,
                store=self.store
            )
            
            logger.info("✓ Agent构建完成 (router -> generator -> memory_extractor)")
            
        except Exception as e:
            logger.error(f"Agent构建失败: {e}")
            raise
    
    def generate_answer(
        self,
        query: str,
        thread_id: str = "default",
        user_id: str = "default",
        documents: List[Document] = None  # 可选：外部直接传入文档，跳过路由
    ) -> Dict[str, Any]:
        """
        生成回答（非流式）
        
        参数:
            query: 用户问题
            thread_id: 会话线程ID（短期记忆隔离）
            user_id: 用户ID（长期记忆隔离）
            documents: 可选，外部直接传入的文档（如果提供则跳过路由检索）
            
        返回:
            包含response、route_analysis等的字典
        """
        if not self.agent:
            raise ValueError("Agent未初始化，请先调用build_agent()")
        
        # 构建初始状态（query在messages中，无需单独字段）
        initial_state = {
            "messages": [HumanMessage(content=query)],
            "documents": documents or [],
            "route_analysis": None
        }
        
        # 调用Agent
        result = self.agent.invoke(
            initial_state,
            config={
                "configurable": {
                    "thread_id": thread_id,
                    "user_id": user_id
                }
            }
        )
        
        # 提取结果
        messages = result.get("messages", [])
        last_ai_message = None
        for msg in reversed(messages):
            if isinstance(msg, AIMessage):
                last_ai_message = msg
                break
        
        response_text = last_ai_message.content if last_ai_message else "抱歉，生成回答时出错。"
        
        return {
            "response": response_text,
            "thread_id": thread_id,
            "user_id": user_id,
            "route_analysis": result.get("route_analysis"),
            "documents_count": len(result.get("documents", []))
        }
    
    def generate_answer_stream(
        self,
        query: str,
        thread_id: str = "default",
        user_id: str = "default",
        documents: List[Document] = None
    ) -> Generator[str, None, None]:
        """
        流式生成回答
        
        参数:
            query: 用户问题
            thread_id: 会话线程ID
            user_id: 用户ID
            documents: 可选，外部直接传入的文档
            
        Yields:
            回答的文本片段
        """
        if not self.agent:
            raise ValueError("Agent未初始化，请先调用build_agent()")
        
        initial_state = {
            "messages": [HumanMessage(content=query)],
            "documents": documents or [],
            "route_analysis": None
        }
        
        try:
            last_content = ""
            for chunk in self.agent.stream(
                initial_state,
                config={
                    "configurable": {
                        "thread_id": thread_id,
                        "user_id": user_id
                    }
                },
                stream_mode="values"
            ):
                messages = chunk.get("messages", [])
                if messages:
                    last_msg = messages[-1]
                    if isinstance(last_msg, AIMessage) and last_msg.content:
                        # 只yield新增的内容
                        new_content = last_msg.content
                        if new_content != last_content:
                            # 计算增量
                            if new_content.startswith(last_content):
                                delta = new_content[len(last_content):]
                                if delta:
                                    yield delta
                            else:
                                yield new_content
                            last_content = new_content
        except Exception as e:
            logger.error(f"流式生成失败: {e}")
            yield f"抱歉，生成回答时出现错误：{str(e)}"
    
    def store_user_memory(
        self,
        user_id: str,
        memory_data: str,
        memory_key: str = None
    ):
        """存储用户长期记忆"""
        if not self.store:
            raise ValueError("Store未初始化，请先调用build_agent()")
        
        if not memory_key:
            memory_key = str(uuid.uuid4())
        
        self.store.put(
            namespace=("memories", user_id),
            key=memory_key,
            value={"data": memory_data}
        )
        logger.info(f"✓ 已存储用户{user_id}的记忆: {memory_data[:50]}...")
    
    def retrieve_user_memories(
        self,
        user_id: str,
        query: str = None,
        limit: int = 5
    ) -> List[Dict]:
        """检索用户长期记忆"""
        if not self.store:
            raise ValueError("Store未初始化，请先调用build_agent()")
        
        try:
            if query:
                results = self.store.search(
                    ("memories", user_id),
                    query=query,
                    limit=limit
                )
            else:
                results = self.store.search(
                    ("memories", user_id),
                    limit=limit
                )
            
            return [{"key": r.key, "data": r.value.get("data", "")} for r in results]
        except Exception as e:
            logger.error(f"检索记忆失败: {e}")
            return []
    
    def clear_user_memories(self, user_id: str):
        """清空用户的所有长期记忆"""
        if not self.store:
            raise ValueError("Store未初始化，请先调用build_agent()")
        
        try:
            memories = self.retrieve_user_memories(user_id, limit=100)
            for memory in memories:
                self.store.delete(
                    namespace=("memories", user_id),
                    key=memory["key"]
                )
            logger.info(f"✓ 已清空用户{user_id}的所有记忆")
        except Exception as e:
            logger.error(f"清空记忆失败: {e}")
    
    def _build_context(self, documents: List[Document], max_length: int = 2000) -> str:
        """将文档列表构建为上下文字符串"""
        context_parts = []
        current_length = 0
        
        for i, doc in enumerate(documents, 1):
            metadata_info = f"【食谱{i}】"
            if 'dish_name' in doc.metadata:
                metadata_info += f"{doc.metadata['dish_name']}"
            if 'category' in doc.metadata:
                metadata_info += f" | 分类：{doc.metadata['category']}"
            if 'difficulty' in doc.metadata:
                metadata_info += f" | 难度：{doc.metadata['difficulty']}"
            
            doc_text = f"{metadata_info}\n{doc.page_content}"
            
            if current_length + len(doc_text) > max_length:
                break
            
            context_parts.append(doc_text)
            current_length += len(doc_text)
        
        return "\n\n".join(context_parts)