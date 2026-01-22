
import json
import logging
from collections import defaultdict, deque
from typing import List, Dict, Tuple, Any, Optional, Set
from dataclasses import dataclass
from enum import Enum

from langchain_core.documents import Document
from neo4j import GraphDatabase

logger = logging.getLogger(__name__)


class QueryType(Enum):
    """查询类型枚举"""
    ENTITY_RELATION = "entity_relation"  # 实体关系查询：A和B有什么关系？
    MULTI_HOP = "multi_hop"  # 多跳查询：A通过什么连接到C？
    SUBGRAPH = "subgraph"  # 子图查询：A相关的所有信息
    PATH_FINDING = "path_finding"  # 路径查找：从A到B的最佳路径
    CLUSTERING = "clustering"  # 聚类查询：和A相似的都有什么？

@dataclass
class GraphQuery:
    """图查询结构"""
    query_type: QueryType
    source_entities: List[str]
    target_entities: List[str] = None
    relation_types: List[str] = None
    max_depth: int = 2
    max_nodes: int = 50
    constraints: Dict[str, Any] = None

@dataclass
class GraphPath:
    """图路径结构"""
    nodes: List[Dict[str, Any]]
    relationships: List[Dict[str, Any]]
    path_length: int
    relevance_score: float
    path_type: str

@dataclass
class KnowledgeSubgraph:
    """知识子图结构"""
    central_nodes: List[Dict[str, Any]]
    connected_nodes: List[Dict[str, Any]]
    relationships: List[Dict[str, Any]]
    graph_metrics: Dict[str, float]
    reasoning_chains: List[List[str]]


class GraphRAGRetriever:
    """
    真正的图RAG检索系统
    核心特点：
    1. 查询意图理解：识别图查询模式
    2. 多跳图遍历：深度关系探索
    3. 子图提取：相关知识网络
    4. 图结构推理：基于拓扑的推理
    5. 动态查询规划：自适应遍历策略
    """
    def __init__(self,config,llm_client):
        self.config=config
        self.llm_client=llm_client
        self.driver=None

        self.entity_cache={}
        self.relation_cache={}
        self.subgraph_cache={}



    def initialize(self):
        try:
            self.driver=GraphDatabase.driver(
                self.config.neo4j_uri,
                auth=(self.config.neo4j_user,self.config.neo4j_password))
            self.driver.verify_connectivity()

            logger.info("Successfully connected to Neo4j")
        except Exception as e:
            logger.error(f"Failed to connect to Neo4j: {e}")
            raise e
    
    def _build_graph_index(self):

        try:
            with self.driver.session() as session:
                entity_query = """
                MATCH (n)
                WHERE n.nodeId IS NOT NULL
                WITH n, COUNT { (n)--() } as degree
                RETURN labels(n) as node_labels, n.nodeId as node_id, 
                       n.name as name, n.category as category, degree
                ORDER BY degree DESC
                LIMIT 1000
                """

                result=session.run(entity_query)
                
                for record in result:
                    node_id=record['node_id']
                    self.entity_cache[node_id]={
                        'labels':record['node_labels'],
                        'name':record['name'],
                        'category':record['category'],
                        'degree':record['degree']
                    }

                relation_query = """
                MATCH ()-[r]->()
                RETURN type(r) as rel_type, count(r) as frequency
                ORDER BY frequency DESC
                """

                result=session.run(relation_query)
                for record in result:
                    rel_type=record['rel_type']
                    self.relation_cache[rel_type]=record['frequency']

                logger.info(f"Built relation cache with {len(self.relation_cache)} relations")

        except Exception as e:
            logger.error(f"Failed to build graph index: {e}")
            raise e

    def understand_graph_query(self,query:str)->GraphQuery:
        """
        理解查询的图结构意图
        这是图RAG的核心：从自然语言到图查询的转换
        """
        prompt = f"""
        作为图数据库专家，分析以下查询的图结构意图，并将自然语言问题映射到**已有图结构**上。
        
        已知图中大致有以下节点和关系：
        - 节点类型：
          - Recipe：菜谱节点，包含 name、description、cuisineType（如"川菜"）、category、tags、prepTime、cookTime 等属性
          - Ingredient：食材节点，包含 name、category（如"蔬菜"、"蛋白质" 等）
          - Category：菜品分类（如"川菜"、"家常菜"、"素菜"）
          - CookingStep：烹饪步骤
        - 主要关系：
          - (Recipe)-[:REQUIRES]->(Ingredient)
          - (Recipe)-[:BELONGS_TO_CATEGORY]->(Category)
          - (Recipe)-[:CONTAINS_STEP]->(CookingStep)
        
        请根据上述图结构分析下面的查询：
        
        查询：{query}
        
        请识别：
        1. 查询类型：
           - entity_relation: 询问实体间的直接关系（如：鸡肉和胡萝卜能一起做菜吗？）
           - multi_hop: 需要多跳推理（如：鸡肉配什么蔬菜？需要：鸡肉→菜品→食材→蔬菜）
           - subgraph: 需要完整子图（如：川菜有什么特色？需要川菜相关的完整知识网络）
           - path_finding: 路径查找（如：从食材到成品菜的制作路径）
           - clustering: 聚类相似性（如：和宫保鸡丁类似的菜有哪些？）
        
        2. source_entities：
           - 只包含在图中**很有可能有对应节点**的具体实体名称
           - 优先选择：菜系（如"川菜"）、具体菜名（如"宫保鸡丁"）、食材名（如"鸡肉"、"豆腐"）
           - 不要把抽象概念或约束（如"糖尿病饮食限制"、"具体川菜菜品"、"健康饮食"、"30分钟内"）放进 source_entities
        
        3. target_entities：
           - 只在确实需要限制「路径终点」时填写
           - 同样只能使用可能出现在 Recipe / Ingredient / Category 节点上的名称（如"蔬菜"、"素菜"、具体菜名）
           - 如果不确定目标实体怎么映射到图中，请返回空列表 []
        
        4. relation_types：本次推理中希望优先考虑的关系类型列表
           - 例如：["REQUIRES", "BELONGS_TO_CATEGORY"]
        
        5. max_depth：建议的图遍历深度（1-3 之间的整数）
        
        6. constraints：可选的**属性级约束**，用于表达图结构之外的过滤条件，例如：
           - 健康/饮食限制（如"糖尿病"、"低糖"）
           - 时间限制（如"30分钟内"）
           - 口味偏好（如"清淡"、"少油"）
           用一个字典描述，例如：
           {{
             "health": ["糖尿病", "低糖"],
             "time": {{"max_minutes": 30}},
             "style": ["川菜"]
           }}
        
        示例1：
        查询："鸡肉配什么蔬菜好？"
        期望分析：这是 multi_hop 查询，需要通过"鸡肉→使用鸡肉的菜品→这些菜品使用的蔬菜"的路径推理。
        
        返回JSON示例：
        {{
          "query_type": "multi_hop",
          "source_entities": ["鸡肉"],
          "target_entities": ["蔬菜"],
          "relation_types": ["REQUIRES", "BELONGS_TO_CATEGORY"],
          "max_depth": 3,
          "constraints": {{}}
        }}
        
        示例2：
        查询："适合糖尿病人吃的低糖川菜有哪些，并且制作时间不超过30分钟？"
        期望分析：
          - 图中可以直接对应的实体：主要是菜系 "川菜"
          - 糖尿病/低糖/30分钟 属于属性级约束，不能当作节点
          - 可以使用 subgraph 或 multi_hop，以 "川菜" 为核心实体，结合属性约束做后续过滤
        
        返回JSON示例：
        {{
          "query_type": "subgraph",
          "source_entities": ["川菜"],
          "target_entities": [],
          "relation_types": ["BELONGS_TO_CATEGORY", "REQUIRES"],
          "max_depth": 2,
          "constraints": {{
            "health": ["糖尿病", "低糖"],
            "time": {{"max_minutes": 30}}
          }}
        }}
        
        请严格返回一个合法的 JSON 对象，不要包含任何多余的说明文字。
        """

        try:
            response=self.llm_client.invoke([{"role":"user","content":prompt}])

            result=response.get("output","")

            return GraphQuery(
                query_type=result.get("query_type","subgraph"),
            source_entities=result.get("source_entities",[]),
            target_entities=result.get("target_entities",[]),
            relation_types=result.get("relation_types",[]),
            max_depth=result.get("max_depth",2),
            max_nodes=50
        )
        except Exception as e:
            logger.error(f"Failed to understand graph query: {e}")
            return GraphQuery(
                query_type=QueryType.SUBGRAPH,
                source_entities=[query],
                max_depth=2,
            )

    def multi_hop_retrieval(self,query:GraphQuery)->List[str]:

        path=[]


        if not self.driver:
            logger.warning("No graph driver available, falling back to keyword search")
            return []

        
        try:
            with self.driver.session() as session:
                source_entities=query.source_entities
                target_keywords=query.target_entities or []
                max_depth=query.max_depth

                # 根据查询类型选择不同的遍历策略
                if query.query_type == QueryType.MULTI_HOP:
                    # 根据是否有目标关键词动态拼接过滤条件
                    target_filter_clause = ""
                    if target_keywords:
                        target_filter_clause = """
                    AND ANY(kw IN $target_keywords WHERE
                        (target.name IS NOT NULL AND (toString(target.name) CONTAINS kw OR kw CONTAINS toString(target.name))) OR
                        (target.category IS NOT NULL AND (toString(target.category) CONTAINS kw OR kw CONTAINS toString(target.category)))
                    )"""
                    
                    cypher_query = f"""
                    // 多跳推理查询
                    UNWIND $source_entities as source_name
                    MATCH (source)
                    WHERE source.name CONTAINS source_name OR source.nodeId = source_name
                    
                    // 执行多跳遍历
                    MATCH path = (source)-[*1..{max_depth}]-(target)
                    WHERE NOT source = target{target_filter_clause}
                    
                    // 计算路径相关性
                    WITH path, source, target,
                         length(path) as path_len,
                         relationships(path) as rels,
                         nodes(path) as path_nodes
                    
                    // 路径评分：短路径 + 高度数节点 + 关系类型匹配
                    WITH path, source, target, path_len, rels, path_nodes,
                         (1.0 / path_len) + 
                         (REDUCE(s = 0.0, n IN path_nodes | s + COUNT {{ (n)--() }}) / 10.0 / size(path_nodes)) +
                         (CASE WHEN ANY(r IN rels WHERE type(r) IN $relation_types) THEN 0.3 ELSE 0.0 END) as relevance
                    
                    ORDER BY relevance DESC
                    LIMIT 20
                    
                    RETURN path, source, target, path_len, rels, path_nodes, relevance
                    """
                    params={
                        "source_entities":source_entities,
                        "relation_types":query.relation_types or []
                    }

                    if target_keywords:
                        params["target_keywords"] = target_keywords


                    result=session.run(cypher_query,params)

                    for record in result:
                        path_data=self._parse_neo4j_path(record)
                        if path_data:
                            path.append(path_data)

                elif query.query_type==QueryType.ENTITY_RELATION:
                    return self._find_entity_relations(query,session)
                elif query.query_type==QueryType.PATH_FINDING:
                    return self._find_shortest_paths(query,session)
        except Exception as e:
            logger.error(f"Failed to retrieve paths: {e}")
            
        
        logger.info(f"Retrieved {len(path)} paths for query: {query}")
        return path

    

    def extract_knowledge_subgraph(self,query:GraphQuery)->List[str]:
        logger.info(f"Extracting knowledge subgraph for query: {query.source_entities}")

        if not self.driver:
            logger.warning("No graph driver available, falling back to keyword search")
            return self._fallback_subgraph_extraction(query)

        try:
            with self.driver.session() as session:
                # 简化的子图提取（不依赖APOC）
                cypher_query = f"""
                // 找到源实体
                UNWIND $source_entities as entity_name
                MATCH (source)
                WHERE source.name CONTAINS entity_name 
                   OR source.nodeId = entity_name
                
                // 获取指定深度的邻居
                MATCH (source)-[r*1..{query.max_depth}]-(neighbor)
                WITH source, collect(DISTINCT neighbor) as neighbors, 
                     collect(DISTINCT r) as relationships
                WHERE size(neighbors) <= $max_nodes
                
                // 计算图指标
                WITH source, neighbors, relationships,
                     size(neighbors) as node_count,
                     size(relationships) as rel_count
                
                RETURN 
                    source,
                    neighbors[0..{query.max_nodes}] as nodes,
                    relationships[0..{query.max_nodes}] as rels,
                    {{
                        node_count: node_count,
                        relationship_count: rel_count,
                        density: CASE WHEN node_count > 1 THEN toFloat(rel_count) / (node_count * (node_count - 1) / 2) ELSE 0.0 END
                    }} as metrics
                """
                result=session.run(cypher_query,{
                    "source_entities":query.source_entities,
                    "max_nodes":query.max_nodes,
                })
                

                records=result.single()

                if records:
                    return self._build_knowledge_subgraph(records)  
                

        except Exception as e:
            logger.error(f"Failed to extract knowledge subgraph: {e}")
            return self._fallback_subgraph_extraction(query)
        

    def _build_knowledge_subgraph(self,record):
        try:
            central_nodes=[dict(record['source'])]
            connected_nodes=[dict(node) for node in record['nodes']]
            relationships=[dict(rel) for rel in record['rels']]
            metrics=record['metrics']

            return KnowledgeSubgraph(
                central_nodes=central_nodes,
                connected_nodes=connected_nodes,
                relationships=relationships,
                graph_metrics=metrics,
                reasoning_chains=[]
            )
        except Exception as e:
            logger.error(f"Failed to build knowledge subgraph: {e}")
            return KnowledgeSubgraph(
                central_nodes=[],
                connected_nodes=[],
                relationships=[],
                graph_metrics={},
                reasoning_chains=[]
            )               




    def graph_structure_reasoning(self,subgraph:KnowledgeSubgraph,query:GraphQuery):

        reasoning_chains=[]

        try:
            reasoning_patterns=self._identify_reasoning_patterns(subgraph)

            for pattern in reasoning_patterns:
                reasoning_chain=self._build_reasoning_chain(pattern,subgraph)
                reasoning_chains.append(reasoning_chain)

            validated_chains=self._validate_reasoning_chains(reasoning_chains,query)

            return validated_chains

        except Exception as e:
            logger.error(f"Failed to perform graph structure reasoning: {e}")
            return []


    def adaptive_query_planning(self,query:GraphQuery):
        
        complexity_score=self._analyze_query_complexity(query)
        
        query_plans=[]

        if complexity_score<0.3:
            plan=GraphQuery(
                query_type=QueryType.ENTITY_RELATION,
                source_entities=[query],
                max_nodes=20,
                max_depth=1
            )
            query_plans.append(plan)
        elif complexity_score<0.7:
            plan=GraphQuery(
                query_type=QueryType.MULTI_HOP,
                source_entities=[query],
                max_nodes=50,
                max_depth=2
            )
            query_plans.append(plan)
        else:
            plan1=GraphQuery(
                query_type=QueryType.MULTI_HOP,
                source_entities=[query],
                max_nodes=50,
                max_depth=3
            )

            plan2=GraphQuery(
                query_type=QueryType.SUBGRAPH,
                source_entities=[query],
                max_nodes=50,
                max_depth=3
            )
            query_plans.extend([plan1,plan2])

        return query_plans

    # 核心搜索函数-main函数
    def graph_rag_search(self,query:GraphQuery,top_k:int=5):

        if not self.driver:
            raise Exception("Neo4j driver is not initialized")
        
        graph_query=self.understand_graph_query(query)

        logger.info(f"查询类型: {graph_query.query_type.value}")

        results=[]

        try:
            if graph_query.query_type in [QueryType.MULTI_HOP,QueryType.PATH_FINDING]:
                paths=self.multi_hop_retrieval(graph_query)
                results.extend(self._paths_to_documents(paths,query))
            elif graph_query.query_type in [QueryType.SUBGRAPH,QueryType.CLUSTERING]:
                subgraph=self.extract_knowledge_subgraph(graph_query)

                reasoning_chains=self.graph_structure_reasoning(subgraph,query)

                results.extend(self._subgraph_to_documents(subgraph,reasoning_chains,query))
            elif graph_query.query_type in [QueryType.ENTITY_RELATION]:
                paths=self.multi_hop_retrieval(graph_query)
                results.extend(self._paths_to_documents(paths,query))

            results=self._rank_by_graph_relevance(results,query)

            return results[:top_k]

        except Exception as e:
            logger.error(f"Failed to perform graph rag search: {e}")
            return []
                
        
   
    def _paths_to_documents(self,paths,query):
        documents = []
        
        for i, path in enumerate(paths):
            path_desc = self._build_path_description(path)
            
            doc = Document(
                page_content=path_desc,
                metadata={
                    "search_type": "graph_path",
                    "path_length": path.path_length,
                    "relevance_score": path.relevance_score,
                    "path_type": path.path_type,
                    "node_count": len(path.nodes),
                    "relationship_count": len(path.relationships),
                    "recipe_name": path.nodes[0].get("name", "图结构结果") if path.nodes else "图结构结果"
                }
            )
            documents.append(doc)
            
        return documents
            
        

    def _parse_neo4j_path(self,record):
        try:
            path_nodes=[]
            for node in record["path_nodes"]:
                path_nodes.append(
                    {"node_id":node.get("name",""),
                    "name":node.get("name",""),
                    "labels":list(node.labels),
                    "properties":dict(node)
                    })
            

            relationships=[]

            for rel in record["rels"]:
                relationships.append(
                    {
                        "type":type(rel).__name__,
                        "properties":dict(rel)
                    }
                )     
            

            return GraphPath(
                nodes=path_nodes,
                relationships=relationships,
                path_length=record["path_len"],
                relevance_score=record["relevance"],
                path_type="multi_hop"
            )
        except Exception as e:
            logger.error(f"Failed to parse path: {e}")
            return None
    
    def _build_path_description(self, path: GraphPath):
        """构建包含详细节点信息的路径描述"""
        if not path:
            return "空路径"
        
        desc_parts = []
        
        for i, node in enumerate(path.nodes):
            node_props = node.get("properties", {})
            node_name = node.get("name", f"节点{i}")
            node_labels = node.get("labels", [])
            
            # 构建节点的详细描述
            node_desc = f"\n### {node_name}\n"
            
            # Recipe节点：包含完整菜谱信息
            if "Recipe" in node_labels:
                if node_props.get("description"):
                    node_desc += f"**描述**: {node_props['description']}\n"
                if node_props.get("cuisineType"):
                    node_desc += f"**菜系**: {node_props['cuisineType']}\n"
                if node_props.get("difficulty"):
                    node_desc += f"**难度**: {node_props['difficulty']}星\n"
                if node_props.get("prepTime") or node_props.get("cookTime"):
                    node_desc += f"**时间**: 准备{node_props.get('prepTime', '未知')} + 烹饪{node_props.get('cookTime', '未知')}\n"
                if node_props.get("tags"):
                    node_desc += f"**标签**: {node_props['tags']}\n"
            
            # Ingredient节点：包含食材信息
            elif "Ingredient" in node_labels:
                if node_props.get("category"):
                    node_desc += f"**分类**: {node_props['category']}\n"
                if node_props.get("amount") and node_props.get("unit"):
                    node_desc += f"**推荐用量**: {node_props['amount']}{node_props['unit']}\n"
                if node_props.get("description"):
                    node_desc += f"**说明**: {node_props['description']}\n"
            
            # CookingStep节点：包含步骤详情
            elif "CookingStep" in node_labels:
                if node_props.get("description"):
                    node_desc += f"**操作**: {node_props['description']}\n"
                if node_props.get("methods"):
                    node_desc += f"**手法**: {node_props['methods']}\n"
                if node_props.get("tools"):
                    node_desc += f"**工具**: {node_props['tools']}\n"
                if node_props.get("timeEstimate"):
                    node_desc += f"**耗时**: {node_props['timeEstimate']}\n"
            
            # 其他节点：显示分类和描述
            else:
                if node_props.get("category"):
                    node_desc += f"**分类**: {node_props['category']}\n"
                if node_props.get("description"):
                    node_desc += f"**描述**: {node_props['description']}\n"
            
            desc_parts.append(node_desc)
            
            # 添加关系描述
            if i < len(path.relationships):
                rel = path.relationships[i]
                rel_type = rel.get("type", "相关")
                rel_props = rel.get("properties", {})
                
                rel_desc = f"\n**--[{rel_type}]-->**"
                # 如果关系有额外属性（如用量），也展示出来
                if rel_props.get("amount") and rel_props.get("unit"):
                    rel_desc += f" (用量: {rel_props['amount']}{rel_props['unit']})"
                if rel_props.get("stepOrder"):
                    rel_desc += f" (步骤{rel_props['stepOrder']})"
                rel_desc += "\n"
                desc_parts.append(rel_desc)
        
        return "".join(desc_parts)
    
    def _build_subgraph_description(self, subgraph: KnowledgeSubgraph):
        """构建包含详细信息的子图描述"""
        if not subgraph:
            return "空子图"
        
        desc_parts = ["\n## 知识子图分析\n"]
        
        # 1. 中心节点详细信息
        desc_parts.append("\n### 核心实体\n")
        for node in subgraph.central_nodes:
            node_name = node.get("name", "未知")
            desc_parts.append(f"\n**{node_name}**\n")
            
            if node.get("description"):
                desc_parts.append(f"- 描述: {node['description']}\n")
            if node.get("category"):
                desc_parts.append(f"- 分类: {node['category']}\n")
            if node.get("cuisineType"):
                desc_parts.append(f"- 菜系: {node['cuisineType']}\n")
            if node.get("difficulty"):
                desc_parts.append(f"- 难度: {node['difficulty']}星\n")
        
        # 2. 关键关联节点（取前10个最相关的）
        desc_parts.append("\n### 关联实体\n")
        for i, node in enumerate(subgraph.connected_nodes[:10]):
            node_name = node.get("name", "未知")
            node_category = node.get("category", "")
            label_hint = "（菜谱）" if "Recipe" in str(node.get("labels", [])) else \
                        "（食材）" if "Ingredient" in str(node.get("labels", [])) else \
                        "（步骤）" if "CookingStep" in str(node.get("labels", [])) else ""
            
            desc_parts.append(f"- {node_name}{label_hint}")
            if node_category:
                desc_parts.append(f" [{node_category}]")
            desc_parts.append("\n")
        
        # 3. 图结构统计
        desc_parts.append("\n### 图结构信息\n")
        desc_parts.append(f"- 总节点数: {len(subgraph.connected_nodes)}\n")
        desc_parts.append(f"- 总关系数: {len(subgraph.relationships)}\n")
        
        if subgraph.graph_metrics:
            density = subgraph.graph_metrics.get("density", 0.0)
            desc_parts.append(f"- 图密度: {density:.3f} (值越大说明实体间关联越紧密)\n")
        
        # 4. 推理链（如果有）
        if subgraph.reasoning_chains:
            desc_parts.append("\n### 推理路径\n")
            for chain in subgraph.reasoning_chains[:3]:
                desc_parts.append(f"- {chain}\n")
        
        return "".join(desc_parts)
        

    def _subgraph_to_documents(self, subgraph: KnowledgeSubgraph, 
                              reasoning_chains: List[str], query: str) -> List[Document]:
        """将知识子图转换为Document对象"""
        documents = []
        
        # 子图整体描述
        subgraph_desc = self._build_subgraph_description(subgraph)
        
        doc = Document(
            page_content=subgraph_desc,
            metadata={
                "search_type": "knowledge_subgraph",
                "node_count": len(subgraph.connected_nodes),
                "relationship_count": len(subgraph.relationships),
                "graph_density": subgraph.graph_metrics.get("density", 0.0),
                "reasoning_chains": reasoning_chains,
                "recipe_name": subgraph.central_nodes[0].get("name", "知识子图") if subgraph.central_nodes else "知识子图"
            }
        )
        documents.append(doc)
        
        return documents
        
    def _rank_by_graph_relevance(self, documents: List[Document], query: str) -> List[Document]:
        """基于图结构相关性排序"""
        return sorted(documents, 
                     key=lambda x: x.metadata.get("relevance_score", 0.0), 
                     reverse=True)


    def _analyze_query_complexity(self, query: str) -> float:
        """分析查询复杂度"""
        complexity_indicators = ["什么", "如何", "为什么", "哪些", "关系", "影响", "原因"]
        score = sum(1 for indicator in complexity_indicators if indicator in query)
        return min(score / len(complexity_indicators), 1.0)

    def _find_entity_relations(self, graph_query: GraphQuery, session) -> List[GraphPath]:
        """查找实体间的直接关系"""
        paths = []
        try:
            source_entities = graph_query.source_entities
            target_entities = graph_query.target_entities or []
            
            if len(source_entities) < 1:
                return paths
            
            # 如果有两个实体，查找它们之间的直接关系
            if target_entities:
                cypher_query = """
                UNWIND $source_entities as source_name
                UNWIND $target_entities as target_name
                MATCH (source)-[r]-(target)
                WHERE (source.name CONTAINS source_name OR source.nodeId = source_name)
                  AND (target.name CONTAINS target_name OR target.nodeId = target_name)
                RETURN source, r, target, type(r) as rel_type
                LIMIT 20
                """
                result = session.run(cypher_query, {
                    "source_entities": source_entities,
                    "target_entities": target_entities
                })
            else:
                # 只有源实体，查找其所有直接关系
                cypher_query = """
                UNWIND $source_entities as source_name
                MATCH (source)-[r]-(target)
                WHERE source.name CONTAINS source_name OR source.nodeId = source_name
                RETURN source, r, target, type(r) as rel_type
                LIMIT 20
                """
                result = session.run(cypher_query, {
                    "source_entities": source_entities
                })
            
            for record in result:
                source_node = dict(record["source"])
                target_node = dict(record["target"])
                rel_type = record["rel_type"]
                
                path = GraphPath(
                    nodes=[source_node, target_node],
                    relationships=[{"type": rel_type, "properties": dict(record["r"])}],
                    path_length=1,
                    relevance_score=1.0,
                    path_type="entity_relation"
                )
                paths.append(path)
                
        except Exception as e:
            logger.error(f"Failed to find entity relations: {e}")
        
        return paths
    
    def _find_shortest_paths(self, graph_query: GraphQuery, session) -> List[GraphPath]:
        """查找两个实体间的最短路径"""
        paths = []
        try:
            source_entities = graph_query.source_entities
            target_entities = graph_query.target_entities or []
            max_depth = graph_query.max_depth
            
            if not source_entities or not target_entities:
                logger.warning("Path finding requires both source and target entities")
                return paths
            
            cypher_query = f"""
            UNWIND $source_entities as source_name
            UNWIND $target_entities as target_name
            MATCH (source), (target)
            WHERE (source.name CONTAINS source_name OR source.nodeId = source_name)
              AND (target.name CONTAINS target_name OR target.nodeId = target_name)
            MATCH path = shortestPath((source)-[*1..{max_depth}]-(target))
            WITH path, nodes(path) as path_nodes, relationships(path) as rels, length(path) as path_len
            RETURN path_nodes, rels, path_len, 1.0 / path_len as relevance
            ORDER BY path_len ASC
            LIMIT 10
            """
            
            result = session.run(cypher_query, {
                "source_entities": source_entities,
                "target_entities": target_entities
            })
            
            for record in result:
                path_data = self._parse_neo4j_path(record)
                if path_data:
                    path_data.path_type = "shortest_path"
                    paths.append(path_data)
                    
        except Exception as e:
            logger.error(f"Failed to find shortest paths: {e}")
        
        return paths


    def _build_reasoning_chain(self, pattern: str, subgraph: KnowledgeSubgraph) -> Optional[str]:
        """构建推理链"""
        return f"基于{pattern}的推理链"
    
    def _validate_reasoning_chains(self, chains: List[str], query: str) -> List[str]:
        """验证推理链"""
        return chains[:3]


    def _identify_reasoning_patterns(self, subgraph: KnowledgeSubgraph) -> List[str]:
        """识别推理模式"""
        return ["因果关系", "组成关系", "相似关系"]

    def _fallback_subgraph_extraction(self, graph_query: GraphQuery) -> KnowledgeSubgraph:
        """降级子图提取"""
        return KnowledgeSubgraph(
            central_nodes=[],
            connected_nodes=[],
            relationships=[],
            graph_metrics={},
            reasoning_chains=[]
        )
        

                
        