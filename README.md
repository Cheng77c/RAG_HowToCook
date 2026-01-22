# RAG_HowToCook

基于 GraphRAG + 混合检索的中文食谱智能问答系统，使用 [HowToCook](https://github.com/Anduin2017/HowToCook) 项目的菜谱数据作为知识库。

## 功能特点

- **混合检索**: 双层检索（实体级 + 主题级）结合向量增强检索
- **智能路由**: 自动分析查询特点，选择最优检索策略
- **知识图谱**: Neo4j 存储菜谱、食材、步骤的关系网络
- **向量检索**: Milvus 向量数据库实现语义相似搜索
- **双层记忆**: PostgreSQL 存储短期对话历史 + 长期用户偏好
- **偏好学习**: 自动提取并记忆用户口味偏好
- **流式输出**: 实时生成回答，体验更流畅

## 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                    LangGraph Agent                          │
├─────────────────────────────────────────────────────────────┤
│  ┌──────────┐    ┌──────────┐    ┌───────────────────┐     │
│  │  Router  │───▶│Generator │───▶│ Memory Extractor  │     │
│  │  Node    │    │  Node    │    │      Node         │     │
│  └────┬─────┘    └────┬─────┘    └─────────┬─────────┘     │
│       │               │                    │               │
├───────┼───────────────┼────────────────────┼───────────────┤
│       ▼               ▼                    ▼               │
│  ┌─────────────────────────┐    ┌──────────────────┐       │
│  │   Intelligent Router    │    │  PostgreSQL      │       │
│  │  ┌─────────┬─────────┐  │    │  ┌────────────┐  │       │
│  │  │Traditional│GraphRAG│  │    │  │ Checkpointer│ │       │
│  │  │ Hybrid   │Retriever│  │    │  │ (短期记忆) │  │       │
│  │  └────┬────┴────┬────┘  │    │  ├────────────┤  │       │
│  └───────┼─────────┼───────┘    │  │   Store    │  │       │
│          ▼         ▼            │  │ (长期偏好) │  │       │
│    ┌─────────┐ ┌─────────┐      │  └────────────┘  │       │
│    │ Milvus  │ │  Neo4j  │      └──────────────────┘       │
│    │ Vector  │ │  Graph  │                                 │
│    │   DB    │ │   DB    │                                 │
│    └─────────┘ └─────────┘                                 │
└─────────────────────────────────────────────────────────────┘
```

## 项目结构

```
RAG_HowToCook/
├── main.py                          # 主程序入口
├── rag/                             # RAG 核心模块
│   ├── __init__.py                  # 模块导出
│   ├── config.py                    # 配置管理
│   ├── graph_data_preparation.py    # 图数据准备（Neo4j）
│   ├── graph_index.py               # 图索引（实体/关系键值对）
│   ├── milvus_index_construction.py # Milvus 向量索引
│   ├── hybrid_retrieval.py          # 混合检索模块
│   ├── graph_rag_retrieval.py       # 图RAG检索
│   ├── intelligent_query_router.py  # 智能查询路由
│   └── llm_service.py               # LangGraph Agent 服务
├── milvus/                          # Milvus Docker 配置
└── graph_data/                      # 图数据文件
```

## 技术栈

| 组件 | 技术 | 说明 |
|------|------|------|
| **嵌入模型** | BAAI/bge-small-zh-v1.5 | 中文语义向量 |
| **向量数据库** | Milvus | 高性能向量检索 |
| **图数据库** | Neo4j | 知识图谱存储 |
| **记忆存储** | PostgreSQL | 对话历史 + 用户偏好 |
| **LLM** | DeepSeek Chat | 回答生成 |
| **框架** | LangChain + LangGraph | Agent 编排 |

## 快速开始

### 1. 启动依赖服务

```bash
# 启动 Milvus
cd milvus && docker-compose up -d

# 启动 Neo4j（如果使用 Docker）
docker run -d --name neo4j \
  -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/password \
  neo4j:5.18

# 启动 PostgreSQL
docker run -d --name postgres \
  -p 5432:5432 \
  -e POSTGRES_PASSWORD=password \
  postgres:15
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 配置环境变量

创建 `.env` 文件：

```env
# LLM 配置
LLM_API_KEY=your_deepseek_api_key

# Neo4j 配置
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=password

# Milvus 配置
MILVUS_HOST=localhost
MILVUS_PORT=19530

# PostgreSQL 配置
POSTGRES_URI=postgresql://postgres:password@localhost:5432/postgres

# 用户配置（可选，用于保留用户偏好）
RAG_USER_ID=your_user_id
```

### 4. 运行系统

```bash
python main.py
```

## 使用示例

```
💬 您: 帮我推荐几个清淡的菜

🤖 助手: 根据您的需求，我为您推荐以下几道清淡的菜肴：

1. **白灼菜心**
   - 特点：经典粤菜，突出菜心的清甜爽脆...

2. **昂刺鱼豆腐汤**
   - 特点：营养丰富的汤品，汤色奶白，味道鲜美清淡...

✓ 自动存储用户偏好: 口味偏好: 偏爱清淡

💬 您: 查看记忆

📚 已存储的用户偏好:
  1. 口味偏好: 偏爱清淡
```

## 交互命令

| 命令 | 说明 |
|------|------|
| 直接输入问题 | 进行问答 |
| `新会话` / `new` / `reset` | 开始新对话 |
| `查看记忆` / `memories` / `mem` | 查看已存储的偏好 |
| `清空记忆` / `clear` / `clearmem` | 清空偏好记录 |
| `退出` / `quit` / `exit` / `q` | 退出程序 |

## 配置选项

在 `rag/config.py` 中可以调整：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `embedding_model` | `BAAI/bge-small-zh-v1.5` | 嵌入模型 |
| `embedding_dimension` | `512` | 向量维度 |
| `llm_model` | `deepseek-chat` | LLM 模型名称 |
| `temperature` | `0.1` | 生成温度 |
| `max_tokens` | `2048` | 最大生成长度 |
| `milvus_collection` | `cooking_knowledge` | Milvus 集合名 |

## 检索策略

系统会根据查询特点自动选择最优策略：

| 策略 | 适用场景 | 示例 |
|------|----------|------|
| **hybrid_traditional** | 简单信息查找 | "推荐几个清淡的菜" |
| **graph_rag** | 复杂关系推理 | "哪些川菜用到了豆瓣酱？" |
| **combined** | 综合查询 | "比较红烧肉和东坡肉的做法" |

## License

MIT
