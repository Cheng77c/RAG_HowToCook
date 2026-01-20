import os
import logging
from typing import List, Literal, TypedDict, Annotated, Callable, Generator
from operator import add

from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_community.chat_models.moonshot import MoonshotChat
from langchain_core.documents import Document
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.tools import tool

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langchain.agents.middleware import wrap_model_call, AgentState, ModelRequest, ModelResponse
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


@wrap_model_call
def query_rewrite_middleware(
    request: ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse]
) -> ModelResponse:
    """
    智能查询重写中间件。
    
    作用：
    1. 拦截用户的原始输入（HumanMessage）。
    2. 分析对话历史（从 request.messages 中获取，由 Checkpointer 自动维护）。
    3. 调用大模型对模糊或过于口语化的查询进行改写，使其更适合向量检索。
    4. 将改写后的查询存储在 state['rewritten_query'] 中，供后续流程使用。
    """
    messages = request.messages
    if not messages:
        return handler(request)
    
    last_message = messages[-1]
    if not isinstance(last_message, HumanMessage):
        return handler(request)

    original_query = last_message.content
    
    # 从 messages 中提取历史上下文（Checkpointer 自动维护）
    history_context = ""
    if len(messages) >= 3:
        recent_messages = messages[-5:-1]  # 取最近几轮，排除当前消息
        history_context = "\n".join([
            f"{'用户' if isinstance(msg, HumanMessage) else '助手'}: {msg.content[:100]}" 
            for msg in recent_messages if hasattr(msg, 'content')
        ])

    try:
        rewrite_messages = [
            SystemMessage(content="""你是一个智能查询分析助手。分析用户查询，判断是否需要重写以提高食谱搜索效果。

具体明确的查询（直接返回原查询）：包含具体菜品名称、明确的制作询问、具体的烹饪技巧
模糊不清的查询（需要重写）：过于宽泛、缺乏具体信息、口语化表达

重写原则：保持原意、增加烹饪术语、保持简洁
请只输出最终查询，不要解释。"""),
            HumanMessage(content=f"对话历史:\n{history_context}\n\n原始查询: {original_query}" if history_context else f"原始查询: {original_query}")
        ]
        
        response = request.model.invoke(rewrite_messages)
        rewritten_query = response.content.strip()

        if rewritten_query != original_query:
            logger.info(f"Query rewritten: {original_query} -> {rewritten_query}")
            
        return handler(request.override(state={
            **request.state,
            "original_query": original_query,
            "rewritten_query": rewritten_query
        }))
    except Exception as e:
        logger.error(f"Failed to rewrite query: {str(e)}")
        return handler(request.override(state={
            **request.state,
            "original_query": original_query,
            "rewritten_query": original_query
        }))


@wrap_model_call
def query_router_middleware(
    request: ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse]
) -> ModelResponse:
    """
    意图识别与路由中间件。
    
    作用：
    1. 根据重写后的（或原始的）用户查询，判断用户问题的类型。
    2. 分类结果包括：
        - 'list': 用户在寻找推荐、菜品展示或列表（例如："有什么好吃的川菜？"）。
        - 'detail': 用户在询问具体的操作步骤、制作方法（例如："红烧肉怎么做？"）。
        - 'general': 一般性闲聊或非烹饪相关问题。
    3. 将分类结果存储在 state['route_type'] 中，指导后续的回答生成逻辑。
    """
    query = request.state.get("rewritten_query") or request.state.get("original_query")

    if not query:
        messages = request.messages
        if messages and hasattr(messages[-1], "content"):
            query = messages[-1].content

    if not query:
        return handler(request.override(state={**request.state, "route_type": "general"}))

    try:
        route_messages = [
            SystemMessage(content="""将用户问题分类为：
- 'list': 获取菜品列表或推荐
- 'detail': 具体制作方法或详细信息
- 'general': 其他一般性问题
请只输出分类，不要解释。"""),
            HumanMessage(content=query)
        ]

        response = request.model.invoke(route_messages)
        route_type = response.content.strip().lower()

        if route_type not in ['list', 'detail', 'general']:
            route_type = 'general'

        return handler(request.override(state={**request.state, "route_type": route_type}))
    except Exception as e:
        logger.error(f"Failed to route query: {str(e)}")
        return handler(request.override(state={**request.state, "route_type": "general"}))


class GenerationIntegrationModule:
    """
    生成集成模块。
    
    负责：
    1. 管理 LLM 和 Agent 的初始化。
    2. 提供食谱检索工具供 Agent 使用。
    3. 处理用户查询并生成回答。
    """
    
    def __init__(
        self, 
        model_name: str = "deepseek-chat",
        temperature: float = 0.1,
        max_tokens: int = 2048, 
        top_k: int = 3,
        data_module = None,
        retrieval_module = None
    ):
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_k = top_k
        self.data_module = data_module
        self.retrieval_module = retrieval_module
        self.llm = None
        self.agent = None
        self.checkpointer = MemorySaver()
        
        self.setup_llm()

    def setup_llm(self):
        api_key = os.getenv("LLM_API_KEY")
        if not api_key:
            raise ValueError("LLM_API_KEY not found in environment variables")
        self.llm = init_chat_model(
            model=self.model_name,
            api_key=api_key,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        logger.info(f"Setup LLM for model {self.model_name}")

    def _build_agent(self):
        """构建 Agent，在 retrieval_module 和 data_module 设置后调用"""
        self.agent = create_agent(
            model=self.llm,
            tools=[self._create_retrieval_tool()],
            middleware=[
                query_rewrite_middleware,
                query_router_middleware,
            ],
            checkpointer=self.checkpointer,
            system_prompt="""你是一位专业的烹饪助手。你可以通过检索工具获取详细的食谱信息。
请先利用你的知识进行初步分析，如果需要具体的食谱或制作步骤，请务必使用检索工具。
检索到的信息可能包含多个食谱，请根据用户的需求进行整理和回答。"""
        )
        logger.info("Agent built successfully")

    def _create_retrieval_tool(self):
        """创建检索工具（闭包捕获 self）"""
        @tool
        def recipe_retrieval(query: str) -> str:
            """
            食谱信息检索工具。
            
            当你需要关于特定菜品的详细配方、制作步骤、难度、分类等信息时，请调用此工具。
            
            参数:
                query (str): 检索关键词，通常应包含菜名或烹饪技巧（例如："红烧肉的做法"、"如何处理鲈鱼"）。
                
            返回:
                str: 检索到的相关食谱片段组合。如果没有找到匹配信息，则返回"未找到相关文档"。
            """
            if not self.retrieval_module or not self.data_module:
                return "检索模块未初始化，无法检索食谱信息。"
            
            relevant_chunks = self.retrieval_module.hybrid_search(query, top_k=self.top_k)

            if not relevant_chunks:
                return "未找到相关食谱文档。"
            
            relevant_docs = self.data_module.get_parent_documents(relevant_chunks)
            return self._build_context(relevant_docs)
        
        return recipe_retrieval

    def generate_answer(self, query: str, thread_id: str = "default") -> dict:
        """
        使用 Agent 生成回答。
        
        Args:
            query: 用户问题
            thread_id: 会话 ID，用于 Checkpointer 隔离不同对话
            
        Returns:
            包含 query, rewritten_query, route_type, response 的字典
        """
        if not self.agent:
            raise ValueError("Agent 未初始化，请先调用 _build_agent()")
        
        result = self.agent.invoke(
            {"messages": [HumanMessage(content=query)]},
            config={"configurable": {"thread_id": thread_id}}
        )
        
        response = result.get("output", "")
        rewritten_query = result.get("rewritten_query", query)
        route_type = result.get("route_type", "general")
        
        return {
            "query": query,
            "rewritten_query": rewritten_query,
            "route_type": route_type,
            "response": response,
        }

    def generate_answer_stream(self, query: str, thread_id: str = "default") -> Generator[str, None, None]:
        """
        流式生成回答。
        
        Args:
            query: 用户问题
            thread_id: 会话 ID
            
        Yields:
            回答的文本片段
        """
        if not self.agent:
            raise ValueError("Agent 未初始化，请先调用 _build_agent()")
        
        for step in self.agent.stream(
            {"messages": [HumanMessage(content=query)]},
            config={"configurable": {"thread_id": thread_id}}
        ):
            # 遍历 step 中的所有节点输出
            for node_output in step.values():
                if isinstance(node_output, dict) and "messages" in node_output:
                    for msg in node_output["messages"]:
                        if isinstance(msg, AIMessage) and msg.content:
                            yield msg.content

    def _build_context(self, docs: List[Document], max_length: int = 2000) -> str:
        """将文档列表构建为上下文字符串"""
        context_parts = []
        current_length = 0

        for i, doc in enumerate(docs, 1):
            metadata_info = f"【食谱{i}】"
            if 'dish_name' in doc.metadata:
                metadata_info += f"{doc.metadata['dish_name']}"
            if 'category' in doc.metadata:
                metadata_info += f"|分类：{doc.metadata['category']}"
            if 'difficulty' in doc.metadata:
                metadata_info += f"|难度：{doc.metadata['difficulty']}"

            doc_text = f"{metadata_info}\n{doc.page_content}"
            
            if current_length + len(doc_text) > max_length:
                break
            
            context_parts.append(doc_text)
            current_length += len(doc_text)
        
        return "\n\n".join(context_parts)

    def _generate_list_response(self, context_docs: List[Document]) -> str:
        """生成列表类型的回答"""
        if not context_docs:
            return "抱歉，没有找到相关食谱信息。"
        
        dish_names = []
        for doc in context_docs:
            if 'dish_name' in doc.metadata:
                dish_names.append(doc.metadata['dish_name'])
        
        if len(dish_names) == 1:
            return f"为您推荐{dish_names[0]}"
        elif len(dish_names) <= 3:
            return "为您推荐以下菜品：\n" + "\n".join(f"{i+1}. {name}" for i, name in enumerate(dish_names))
        else:
            return "为您推荐以下菜品：\n" + "\n".join(f"{i+1}. {name}" for i, name in enumerate(dish_names[:3]))