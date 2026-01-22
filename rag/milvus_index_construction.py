import logging
import time
from typing import List, Dict, Any, Optional

from pymilvus import MilvusClient, DataType, CollectionSchema, FieldSchema
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
import numpy as np

logger = logging.getLogger(__name__)


class MilvusIndexConstructionModule:
    def __init__(self,host:str="localhost",port:int=19530,collection_name:str="cooking_knowledge",dimension:int=512,model_name:str="BAAI/bge-small-zh-v1.5"):
        self.host=host
        self.port=port
        self.collection_name=collection_name
        self.dimension=dimension
        self.model_name=model_name
        self.client=None
        self.embeddings=None
        self.collection_created=False

        self._setup_client()
        self._setup_embeddings()


    def _safe_truncate(self,text:str,max_length:int):
        if text is None:
            return ""
        return str(text)[:max_length]

    def _safe_int(self, value, default=0):
        """安全转换为整数"""
        if value is None:
            return default
        if isinstance(value, int):
            return value
        try:
            # 移除引号和空白
            cleaned = str(value).strip().strip('"').strip("'")
            if not cleaned:
                return default
            return int(float(cleaned))
        except (ValueError, TypeError):
            return default

    
    def _setup_client(self):
        try:
            self.client=MilvusClient(host=self.host,port=self.port)
            logger.info("Successfully connected to Milvus")
        except Exception as e:
            logger.error(f"Failed to connect to Milvus: {e}")
            raise e

    def _setup_embeddings(self):
        try:
            self.embeddings=HuggingFaceEmbeddings(model_name=self.model_name,model_kwargs={"device":"cpu"},encode_kwargs={"normalize_embeddings":True})
            logger.info("Successfully initialized embeddings")
        except Exception as e:
            logger.error(f"Failed to initialize embeddings: {e}")
            raise e
    

    def _create_collection_schema(self):
        fields = [
            FieldSchema(name="id", dtype=DataType.VARCHAR, max_length=150, is_primary=True),
            FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=self.dimension),
            FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=15000),
            FieldSchema(name="node_id", dtype=DataType.VARCHAR, max_length=100),
            FieldSchema(name="recipe_name", dtype=DataType.VARCHAR, max_length=300),
            FieldSchema(name="node_type", dtype=DataType.VARCHAR, max_length=100),
            FieldSchema(name="category", dtype=DataType.VARCHAR, max_length=100),
            FieldSchema(name="cuisine_type", dtype=DataType.VARCHAR, max_length=200),
            FieldSchema(name="difficulty", dtype=DataType.INT64),
            FieldSchema(name="doc_type", dtype=DataType.VARCHAR, max_length=50),
            FieldSchema(name="chunk_id", dtype=DataType.VARCHAR, max_length=150),
            FieldSchema(name="parent_id", dtype=DataType.VARCHAR, max_length=100)
        ]

        schema = CollectionSchema(fields, "Cooking Knowledge")


        return schema


    def _create_collection(self,force_recreate:bool=False):
        try:
            if self.client.has_collection(self.collection_name):
                if force_recreate:
                    self.client.drop_collection(self.collection_name)
                else:
                    logger.info("Collection already exists, skipping creation")
                    self.collection_created = True
                    return True

            schema=self._create_collection_schema()
            
            self.client.create_collection(
                collection_name=self.collection_name,
                schema=schema,
                metric_type="COSINE",
                consistency_level="Strong"
            )

            self.collection_created=True

            logger.info("Collection created successfully")
            return True

        except Exception as e:
            logger.error(f"Failed to create collection: {e}")
            return False

    

    def create_index(self):
        try:
            if not self.collection_created:
                raise ValueError("请先创建集合")

            index_params=self.client.prepare_index_params()

            index_params.add_index(
                field_name="vector",
                index_type="HNSW",
                metric_type="COSINE",
                params={"M": 16, "efConstruction": 200}
            )

            self.client.create_index(
                collection_name=self.collection_name,
                index_params=index_params
            )

            logger.info("Index created successfully")
            return True

        except Exception as e:
            logger.error(f"Failed to create index: {e}")
            return False


    def build_vector_index(self,chunks:List[Document]):

        if not chunks:
            logger.warning("No chunks to index")
            return False
        try:
            if not self._create_collection(force_recreate=True):
                return False
            texts=[chunk.page_content for chunk in chunks]
            vectors=self.embeddings.embed_documents(texts)
            
            entities=[]
            
            for i,(chunk,vector) in enumerate(zip(chunks,vectors)):
                entity = {
                    "id": self._safe_truncate(chunk.metadata.get("chunk_id", f"chunk_{i}"), 150),
                    "vector": vector,
                    "text": self._safe_truncate(chunk.page_content, 15000),
                    "node_id": self._safe_truncate(chunk.metadata.get("node_id", ""), 100),
                    "recipe_name": self._safe_truncate(chunk.metadata.get("recipe_name", ""), 300),
                    "node_type": self._safe_truncate(chunk.metadata.get("node_type", ""), 100),
                    "category": self._safe_truncate(chunk.metadata.get("category", ""), 100),
                    "cuisine_type": self._safe_truncate(chunk.metadata.get("cuisine_type", ""), 200),
                    "difficulty": self._safe_int(chunk.metadata.get("difficulty", 0)),
                    "doc_type": self._safe_truncate(chunk.metadata.get("doc_type", ""), 50),
                    "chunk_id": self._safe_truncate(chunk.metadata.get("chunk_id", f"chunk_{i}"), 150),
                    "parent_id": self._safe_truncate(chunk.metadata.get("parent_id", ""), 100)
                }
                entities.append(entity)

            batch_size=100

            for i in range(0,len(entities),batch_size):
                batch_entities=entities[i:i+batch_size]
                self.client.insert(collection_name=self.collection_name, data=batch_entities)
                logger.info(f"Inserted batch {i//batch_size+1}")

            self.client.flush(collection_name=self.collection_name)
            logger.info("Index built successfully")

            if not self.create_index():
                return False

            self.client.load_collection(self.collection_name)
            logger.info("Collection loaded successfully")

            return True
        except Exception as e:
            logger.error(f"Failed to build vector index: {e}")
            return False
        
    

    def add_documents(self,new_chunks:List[Document]):
        if not self.collection_created:
            logger.error("Collection not created")
            return False
        try:
            texts=[chunk.page_content for chunk in new_chunks]
            vectors=self.embeddings.embed_documents(texts)
            
            entities=[]
            
            for i,(chunk,vector) in enumerate(zip(new_chunks,vectors)):
                entity = {
                    "id": self._safe_truncate(chunk.metadata.get("chunk_id", f"chunk_{i}"), 150),
                    "vector": vector,
                    "text": self._safe_truncate(chunk.page_content, 15000),
                    "node_id": self._safe_truncate(chunk.metadata.get("node_id", ""), 100),
                    "recipe_name": self._safe_truncate(chunk.metadata.get("recipe_name", ""), 300),
                    "node_type": self._safe_truncate(chunk.metadata.get("node_type", ""), 100),
                    "category": self._safe_truncate(chunk.metadata.get("category", ""), 100),
                    "cuisine_type": self._safe_truncate(chunk.metadata.get("cuisine_type", ""), 200),
                    "difficulty": self._safe_int(chunk.metadata.get("difficulty", 0)),
                    "doc_type": self._safe_truncate(chunk.metadata.get("doc_type", ""), 50),
                    "chunk_id": self._safe_truncate(chunk.metadata.get("chunk_id", f"chunk_{i}"), 150),
                    "parent_id": self._safe_truncate(chunk.metadata.get("parent_id", ""), 100)
                }
                entities.append(entity)

            self.client.insert(collection_name=self.collection_name,entities=entities) 
            self.client.flush(collection_name=self.collection_name)
            logger.info("Documents added successfully")
            return True
        except Exception as e:
            logger.error(f"Failed to add documents: {e}")
            return False      
    


    def similarity_search(self,query:str,top_k:int=5,filter:Optional[Dict[str,Any]]=None):
        try:
            if not self.collection_created:
                raise ValueError("请先创建集合")
            query_vector=self.embeddings.embed_query(query)
            filter_expr=""
            if filter:
                filter_conditions=[]
                for key,value in filter.items():
                    if isinstance(value,str):
                        filter_conditions.append(f"{key} == '{value}'")
                    elif isinstance(value,int):
                        filter_conditions.append(f"{key} == {value}")
                    elif all(isinstance(v,str) for v in value):
                        value_str='","'.join(value)
                        filter_conditions.append(f"{key} in ({value_str})")
                    else:
                        value_str=','.join(map(str,value))
                        filter_conditions.append(f"{key} in ({value_str})")
                filter_expr=" and ".join(filter_conditions)

            
            search_params={
                "metric_type": "COSINE",
                "params": {"ef": 64}
            }

            search_kwargs = {
                "collection_name": self.collection_name,
                "data": [query_vector],
                "anns_field": "vector",
                "limit": top_k,
                "output_fields": ["text", "node_id", "recipe_name", "node_type", 
                                "category", "cuisine_type", "difficulty", "doc_type",
                                "chunk_id", "parent_id"],
                "search_params": search_params
            }

            if filter_expr:
                search_kwargs["expr"] = filter_expr

            results = self.client.search(**search_kwargs)
            
            formatted_results = []
            if results and len(results)>0:
                for hit in results[0]:
                    result = {
                        "id": hit["id"],
                        "score": hit["distance"],  # 注意：在COSINE距离中，值越大相似度越高
                        "text": hit["entity"]["text"],
                        "metadata": {
                            "node_id": hit["entity"]["node_id"],
                            "recipe_name": hit["entity"]["recipe_name"],
                            "node_type": hit["entity"]["node_type"],
                            "category": hit["entity"]["category"],
                            "cuisine_type": hit["entity"]["cuisine_type"],
                            "difficulty": hit["entity"]["difficulty"],
                            "doc_type": hit["entity"]["doc_type"],
                            "chunk_id": hit["entity"]["chunk_id"],
                            "parent_id": hit["entity"]["parent_id"]
                        }
                    }
                    formatted_results.append(result)
            
            return formatted_results

        except Exception as e:
            logger.error(f"Failed to search: {e}")
            return []
        
    

    def get_collection_stats(self):
        try:
            if not self.collection_created:
                raise ValueError("请先创建集合")
            stats = self.client.get_collection_stats(self.collection_name)
            return {
                "collection_name": self.collection_name,
                "row_count": stats.get("row_count", 0),
                "index_build_progress": stats.get("index_build_progress", 0),
                "stats": stats
            }
        except Exception as e:
            logger.error(f"Failed to get collection stats: {e}")
            return None

    
    def delete_collection(self):
        try:
            if not self.collection_created:
                raise ValueError("请先创建集合")
            self.client.drop_collection(self.collection_name)
            self.collection_created = False
            logger.info(f"Collection {self.collection_name} deleted successfully")
            return True
        except Exception as e:
            logger.error(f"Failed to delete collection: {e}")
            return False

    

    def has_collection(self):
        try:
            return self.client.has_collection(self.collection_name)
        except Exception as e:
            logger.error(f"Failed to check collection: {e}")
            return False


    
    def load_collection(self):
        try:
            if not self.client.has_collection(self.collection_name):
                raise ValueError("集合不存在")
            self.client.load_collection(self.collection_name)
            self.collection_created = True  # 标记集合已就绪
            logger.info(f"Collection {self.collection_name} loaded successfully")
            return True
        except Exception as e:
            logger.error(f"Failed to load collection: {e}")
            return False


    def __del__(self):
        try:
            self.client.close()
            logger.info(f"Collection {self.collection_name} closed successfully")
        except Exception as e:
            logger.error(f"Failed to close collection: {e}")
