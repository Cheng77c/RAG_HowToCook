"""
混合检索模块
基于双层检索范式：实体级 + 主题级检索
结合图结构检索和向量检索，使用Round-robin轮询策略
"""

import json
import logging
from typing import List, Dict, Tuple, Any
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.output_parsers import JsonOutputParser
from langchain_community.retrievers import BM25Retriever
from neo4j import GraphDatabase
from .graph_index import GraphIndexModule

logger = logging.getLogger(__name__)



@dataclass
class RetrievalResult:
    """检索结果数据结构"""
    content: str
    node_id: str
    node_type: str
    relevance_score: float
    retrieval_level: str  # 'low' or 'high'
    metadata: Dict[str, Any]




class HybridRetrievalModule:
    def __init__(self,config,milvus_module,data_module,llm_client):
        self.config=config
        self.milvus_module=milvus_module
        self.data_module=data_module
        self.llm_client=llm_client
        self.bm25_retriever=None

        self.graph_index=GraphIndexModule(config, llm_client)
        self.graph_indexd=False
    

    def initialize(self,chunks:List[Document]):
        self.driver=GraphDatabase.driver(
            self.config.neo4j_uri,
            auth=(self.config.neo4j_user,self.config.neo4j_password)
        )


        if chunks:
            self.bm25_retriever=BM25Retriever.from_documents(chunks)

        
        self._build_graph_index()



    def _build_graph_index(self):

        if self.graph_indexd:
            return

        try:
            recipes=self.data_module.recipes
            ingredients=self.data_module.ingredients
            steps=self.data_module.steps

            self.graph_index.create_entity_kv(recipes,ingredients,steps)

            relationships=self._extract_relationships_from_graph()
            self.graph_index.create_relation_kv(relationships)

            self.graph_index.deduplicate_entities_and_relations()

            self.graph_indexd=True


            stats=self.graph_index.get_statistics()
            logger.info(f"Graph index built successfully: {stats}")
        except Exception as e:
            logger.error(f"Failed to build graph index: {e}")
            raise e
         
    
   
    
    def _extract_relationships_from_graph(self):
        relationships=[]

        
        try:
            with self.driver.session() as session:
                query = """
                MATCH (source)-[r]->(target)
                WHERE source.nodeId >= '200000000' OR target.nodeId >= '200000000'
                RETURN source.nodeId as source_id, type(r) as relation_type, target.nodeId as target_id
                LIMIT 1000
                """
                result = session.run(query)

                for record in result:
                    relationships.append((
                        record["source_id"],
                        record["relation_type"],
                        record["target_id"]
                    ))
        except Exception as e:
            logger.error(f"Failed to extract relationships from graph: {e}")
            raise e
        
        return relationships

    

    def extract_query_keywords(self,query:str)->Tuple[List[str],List[str]]:
        """
        提取查询关键词：实体级 + 主题级
        """
        prompt = f"""
        作为烹饪知识助手，请分析以下查询并提取关键词，分为两个层次：

        查询：{query}

        提取规则：
        1. 实体级关键词：具体的食材、菜品名称、工具、品牌等有形实体
           - 例如：鸡胸肉、西兰花、红烧肉、平底锅、老干妈
           - 对于抽象查询，推测相关的具体食材/菜品

        2. 主题级关键词：抽象概念、烹饪主题、饮食风格、营养特点等
           - 例如：减肥、低热量、川菜、素食、下饭菜、快手菜
           - 排除动作词：推荐、介绍、制作、怎么做等

        示例：
        查询："推荐几个减肥菜" 
        {{
            "entity_keywords": ["鸡胸肉", "西兰花", "水煮蛋", "胡萝卜", "黄瓜"],
            "topic_keywords": ["减肥", "低热量", "高蛋白", "低脂"]
        }}

        查询："川菜有什么特色"
        {{
            "entity_keywords": ["麻婆豆腐", "宫保鸡丁", "水煮鱼", "辣椒", "花椒"],
            "topic_keywords": ["川菜", "麻辣", "香辣", "下饭菜"]
        }}

        请严格按照JSON格式返回，不要包含多余的文字：
        {{
            "entity_keywords": ["实体1", "实体2", ...],
            "topic_keywords": ["主题1", "主题2", ...]
        }}
        """

        try:
            response=self.llm_client.invoke(prompt)
            keywords=JsonOutputParser().parse(response.content)
            return keywords["entity_keywords"],keywords["topic_keywords"]
        except Exception as e:
            logger.error(f"Failed to extract query keywords: {e}")
            keywords=query.split()
            return keywords[:3],keywords[3:6] if len(keywords)>3 else keywords
        
    def entity_level_retrieval(self,query:str,entity_keywords:List[str],top_k:int=5)->List[RetrievalResult]:
        """
        实体级检索：专注于具体实体和关系
        使用图索引的键值对结构进行检索
        """

        results=[]

        for keyword in entity_keywords:
            entities=self.graph_index.get_entity_by_key(keyword)


            for entity in entities:
                neighbors=self._get_node_neighbors(entity.metadata["node_id"],max_neighbors=3)

                enhance_content=entity.value_content

                if neighbors:
                    neighbor_names=[n["name"] for n in neighbors]
                    enhance_content+=f"\n\n相关实体：{', '.join(neighbor_names)}"
                

                results.append(
                    RetrievalResult(
                        content=enhance_content,
                        node_id=entity.metadata["node_id"],
                        node_type=entity.entity_type,
                        relevance_score=0.9,
                        retrieval_level="entity",
                        metadata={
                            "entity_name": entity.entity_name,
                            "entity_type": entity.entity_type,
                            "index_keys": entity.index_keys,
                            "match_key": keyword,
                        }
                    )
                )

        if len(results)<top_k:
            neo4j_results=self._neo4j_entity_level_search(entity_keywords,top_k-len(results))
            results.extend(neo4j_results)

        results=sorted(results,key=lambda x:x.relevance_score,reverse=True)[:top_k]

        return results
    

    def topic_level_retrieval(self,query:str,topic_keywords:List[str],top_k:int=5)->List[RetrievalResult]:
        """
        主题级检索：专注于概念和关系
        使用图索引的键值对结构进行检索
        """

        results=[]

        for keyword in topic_keywords:
            entities=self.graph_index.get_entity_by_key(keyword)


            for entity in entities:

                if entity.entity_type=="Recipe":
                    content_parts=[
                        f"主题分类：{keyword}",
                        entity.value_content
                    ]
                    enhance_content="\n".join(content_parts)
              

                results.append(
                    RetrievalResult(
                        content=enhance_content,
                        node_id=entity.metadata["node_id"],
                        node_type=entity.entity_type,
                        relevance_score=0.85,
                        retrieval_level="topic",
                        metadata={
                            "entity_name": entity.entity_name,
                            "entity_type": entity.entity_type,
                            "source": "category_match",
                            "match_key": keyword
                        }
                    )
                )

            
                relations=self.graph_index.get_relation_by_key(keyword)

                for relation in relations:

                    source_entity=self.graph_index.get_entity_by_key(relation.source_entity)
                    target_entity=self.graph_index.get_entity_by_key(relation.target_entity)

                    if source_entity and target_entity:
                        content_parts=[
                            f"主题:{keyword}",
                            relation.value_content,
                            f"相关菜品：{source_entity.entity_name},{target_entity.entity_name}"
                        ]


                    if source_entity.entity_type=="Recipe":
                        content_parts.append(f"菜品详细：{source_entity.value_content.split('\n')[0]}")

                    results.append(
                        RetrievalResult(
                            content="\n".join(content_parts),
                            node_id=relation.metadata["node_id"],
                            node_type=source_entity.entity_type,
                            relevance_score=0.95,
                            retrieval_level="topic",
                            metadata={
                                 "relation_id": relation.relation_id,
                                 "relation_type": relation.relation_type,
                                 "source_name": source_entity.entity_name,
                                 "target_name": target_entity.entity_name,
                                 "matched_keyword": keyword,
                                 "index_keys": relation.index_keys
                            }
                        )
                    )
                
        if len(results)<top_k:
            neo4j_results=self._neo4j_entity_level_search(topic_keywords,top_k-len(results))
            results.extend(neo4j_results)

        results=sorted(results,key=lambda x:x.relevance_score,reverse=True)[:top_k]

        return results  
            
        


    def _neo4j_entity_level_search(self,keywords:List[str],top_k:int=5)->List[RetrievalResult]:
        results=[]

        
        try:
            with self.driver.session() as session:
                cypher_query = """
                UNWIND $keywords as keyword
                CALL db.index.fulltext.queryNodes('recipe_fulltext_index', keyword + '*') 
                YIELD node, score
                WHERE node:Recipe
                RETURN 
                    node.nodeId as node_id,
                    node.name as name,
                    node.description as description,
                    labels(node) as labels,
                    score
                ORDER BY score DESC
                LIMIT $limit
                """
                
                result = session.run(cypher_query, {
                    "keywords": keywords,
                    "limit": top_k
                })
                
                for record in result:
                    content_parts = []
                    if record["name"]:
                        content_parts.append(f"菜品: {record['name']}")
                    if record["description"]:
                        content_parts.append(f"描述: {record['description']}")
                    
                    results.append(RetrievalResult(
                        content='\n'.join(content_parts),
                        node_id=record["node_id"],
                        node_type="Recipe",
                        relevance_score=float(record["score"]) * 0.7,  # 补充检索得分较低
                        retrieval_level="entity",
                        metadata={
                            "name": record["name"],
                            "labels": record["labels"],
                            "source": "neo4j_fallback"
                        }
                    ))
                    
        except Exception as e:
            logger.error(f"Neo4j补充检索失败: {e}")
            
        return results
        

    def dual_level_retrieval(self,query:str,top_k:int=5)->List[RetrievalResult]:
        """
        双层检索：结合实体级和主题级检索
        """
        entity_keywords,topic_keywords=self.extract_query_keywords(query)

        entity_results=self.entity_level_retrieval(query,entity_keywords,top_k)
        topic_results=self.topic_level_retrieval(query,topic_keywords,top_k)

        combined_results=entity_results+topic_results

        
        seen_nodes=set()
        final_results=[]
        for result in sorted(combined_results,key=lambda x:x.relevance_score,reverse=True):
            if result.node_id not in seen_nodes:
                seen_nodes.add(result.node_id)
                final_results.append(result)
        

        documents=[]

        for result in final_results[:top_k]:
            recipe_name=result.metadata.get("name") or result.metadata.get("entity_name","未知菜品")


            doc=Document(
                page_content=result.content,
                metadata={
                    "node_id": result.node_id,
                    "node_type": result.node_type,
                    "retrieval_level": result.retrieval_level,
                    "relevance_score": result.relevance_score,
                    "recipe_name": recipe_name,  # 确保有recipe_name字段
                    "search_type": "dual_level",  # 设置搜索类型
                    **result.metadata
                }
            )
            documents.append(doc)
            

        return documents

        
    def vector_search_enhanced(self,query:str,top_k:int=5)->List[Document]:
        """
        向量搜索增强：结合向量搜索和图谱检索
        """
        try:
            vector_docs=self.milvus_module.similarity_search(query,top_k)

            enhanced_docs=[]

            for result in vector_docs:
                content=result.get("text","")
                metadata=result.get("metadata",{})
                node_id=metadata.get("node_id")
                if node_id:
                    neighbors=self._get_node_neighbors(node_id,3)
                    if neighbors:
                        neighbor_names = [n.get("name","") for n in neighbors if n.get("name")]
                        if neighbor_names:
                            neighbors_info=f"\n相关信息:{', '.join(neighbor_names)}"
                            content+=neighbors_info

                recipe_name=metadata.get("name","未知菜品")
                vector_score=metadata.get("score",0)

                doc=Document(
                    page_content=content,
                    metadata={
                        **metadata,
                        "recipe_name":recipe_name,
                        "score":vector_score,
                        "search_type":"vector_enhanced",
                    }
                )
                enhanced_docs.append(doc)

            return enhanced_docs[:top_k]
        except Exception as e:
            logger.error(f"Failed to perform vector search enhanced: {e}")
            return []
        
        

    
    def _get_node_neighbors(self,node_id:str,max_neighbors:int=3)->List[Dict[str,Any]]:
        """
        获取节点的邻居节点
        """

        try:
            with self.driver.session() as session:
                query = """
                MATCH (n {nodeId: $node_id})-[r]-(neighbor)
                RETURN neighbor.name as name
                LIMIT $limit
                """
                result = session.run(query,{"node_id":node_id,"limit":max_neighbors})

                neighbors=[]
                for record in result:
                    neighbors.append({
                        "name": record["name"],
                    })
                return neighbors
        except Exception as e:
            logger.error(f"Failed to get neighbors for node {node_id}: {e}")
            return []

    
    def hybrid_search(self,query:str,top_k:int=5)->List[RetrievalResult]:
        """
        混合检索：使用Round-robin轮询合并策略
        公平轮询合并不同检索结果，不使用权重配置
        """


        dual_docs=self.dual_level_retrieval(query,top_k)


        vector_docs=self.vector_search_enhanced(query,top_k)

        
        
        merged_docs=[]

        seen_docs_ids=set()

        
        max_len=max(len(dual_docs),len(vector_docs))
        origin_len=len(dual_docs)+len(vector_docs)

        for i in range(max_len):
            # 双层检索结果
            if i<len(dual_docs):
                doc=dual_docs[i]
                doc_id=doc.metadata.get("node_id",hash(doc.page_content))
                if doc_id not in seen_docs_ids:
                    seen_docs_ids.add(doc_id)
                    doc.metadata["search_method"]="dual_level"
                    doc.metadata["round_robin_order"]=len(merged_docs)
                    doc.metadata["final_score"]=doc.metadata.get("relevance_score",0)
                    merged_docs.append(doc)
            
            if i<len(vector_docs):
                doc=vector_docs[i]
                doc_id=doc.metadata.get("node_id",hash(doc.page_content))
                if doc_id not in seen_docs_ids:
                    seen_docs_ids.add(doc_id)
                    doc.metadata["search_method"]="vector_enhanced"
                    doc.metadata["round_robin_order"]=len(merged_docs)
                    vector_score=doc.metadata.get("score",0)
                    # 将距离转换为相似度分数 (cosine distance -> similarity)
                    similarity_score=max(0, 1-vector_score) if isinstance(vector_score, (int, float)) and vector_score<=1.0 else 0.5

                    doc.metadata["final_score"]=similarity_score

                    merged_docs.append(doc)
        

        logger.info(f"Hybrid search: {len(merged_docs)} documents merged from {len(dual_docs)} dual-level and {len(vector_docs)} vector-enhanced results")
        return merged_docs[:top_k]

    

    def close(self):
        """
        关闭数据库连接
        """
        if self.driver:
            self.driver.close()
            logger.info("Database connection closed")
    