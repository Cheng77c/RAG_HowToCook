# RAG_HowToCook

基于 RAG (Retrieval-Augmented Generation) 技术的中文食谱智能问答系统，使用 [HowToCook](https://github.com/Anduin2017/HowToCook) 项目的菜谱数据作为知识库。

## 功能特点

- 智能食谱检索：基于语义理解的菜谱搜索
- 多轮对话：支持上下文记忆的交互式问答
- 流式输出：实时生成回答，体验更流畅
- 分类统计：自动解析菜品分类、难度等元数据

## 项目结构

```
RAG_HowToCook/
├── main.py                 # 主程序入口
├── rag/                    # RAG 核心模块
│   ├── config.py           # 配置管理
│   ├── data_preparation.py # 数据准备与预处理
│   ├── index_constuction.py# 向量索引构建
│   ├── retrieval_optimization.py # 检索优化
│   └── generation_integration.py # LLM 生成集成
├── data/                   # 菜谱数据目录
└── faiss_index/            # FAISS 向量索引存储
```

## 技术栈

- **嵌入模型**: BAAI/bge-small-zh-v1.5
- **向量数据库**: FAISS
- **LLM**: DeepSeek Chat
- **框架**: LangChain

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

创建 `.env` 文件：

```
LLM_API_KEY=your_api_key_here
```

### 3. 准备数据

将菜谱 Markdown 文件放入 `data/` 目录。

### 4. 运行系统

```bash
python main.py
```

## 使用示例

```
您的问题: 怎么做红烧肉？

回答:
红烧肉的做法如下...

您的问题: 有什么简单的早餐推荐？

回答:
推荐以下几道简单早餐...
```

## 配置选项

在 `rag/config.py` 中可以调整：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `data_path` | `./data` | 数据目录路径 |
| `embedding_model` | `BAAI/bge-small-zh-v1.5` | 嵌入模型 |
| `index_save_path` | `./faiss_index` | 索引保存路径 |
| `llm_model` | `deepseek-chat` | LLM 模型名称 |
| `temperature` | `0.1` | 生成温度 |
| `max_tokens` | `2048` | 最大生成长度 |
| `top_k` | `3` | 检索返回数量 |

## 命令

交互模式下支持：

- 输入问题进行问答
- 输入 `新会话` / `new` / `reset` 开始新对话
- 输入 `退出` / `quit` / `exit` 退出程序

## License

MIT
