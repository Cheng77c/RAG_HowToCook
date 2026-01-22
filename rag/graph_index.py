"""
图索引模块
实现实体和关系的键值对结构 (K,V)
K: 索引键（简短词汇或短语）
V: 详细描述段落（包含相关文本片段）
"""

import json
import logging
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass
from collections import defaultdict
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.documents import Document

logger = logging.getLogger(__name__)



@dataclass
class EntityKeyValue:
    """实体键值对"""
    entity_name:str
    index_keys:List[str]    # 索引键列表
    value_content:str       # 详细描述内容
    entity_type:str         #实体类型 (Recipe, Ingredient, CookingStep)
    metadata:Dict[str,Any]


@dataclass
class RelationKeyValue:
    """关系键值对"""
    relation_id: str
    index_keys: List[str]  # 多个索引键（可包含全局主题）
    value_content: str     # 关系描述内容
    relation_type: str     # 关系类型
    source_entity: str     # 源实体
    target_entity: str     # 目标实体
    metadata: Dict[str, Any]


class GraphIndexModule:
    def __init__(self,config,llm_client):
        self.config=config
        self.llm_client=llm_client


        self.entity_kv_store:Dict[str,EntityKeyValue]=dict()
        self.relation_kv_store:Dict[str,RelationKeyValue]=dict()

        self.key_to_entity:Dict[str,List[str]]=defaultdict(list)
        self.key_to_relation:Dict[str,List[str]]=defaultdict(list)

    def create_entity_kv(self,recipes:List[Any],ingredients:List[Any],steps:List[Any])->EntityKeyValue:

        # 处理菜谱实体
        for recipe in recipes:
            entity_id=recipe.node_id
            props = recipe.properties if hasattr(recipe, 'properties') else {}
            entity_name=props.get("name") or f"菜谱_{entity_id}"

            content_parts = [f"菜品名称: {entity_name}"]

            if props.get('description'):
                content_parts.append(f"描述: {props['description']}")
            if props.get('category'):
                content_parts.append(f"分类: {props['category']}")
            if props.get('cuisineType'):
                content_parts.append(f"菜系: {props['cuisineType']}")
            if props.get('difficulty'):
                content_parts.append(f"难度: {props['difficulty']}")
            if props.get('cookingTime'):
                content_parts.append(f"制作时间: {props['cookingTime']}")

            entity_kv=EntityKeyValue(
                entity_name=entity_name,
                index_keys=[entity_name],
                value_content="\n".join(content_parts),
                entity_type="Recipe",
                metadata={
                    "node_id":entity_id,
                    "properties":props
                }
            )

            self.entity_kv_store[entity_id]=entity_kv
            self.key_to_entity[entity_name].append(entity_id)

        # 处理食材实体
        for ingredient in ingredients:
            entity_id=ingredient.node_id
            props = ingredient.properties if hasattr(ingredient, 'properties') else {}
            entity_name=props.get("name") or f"食材_{entity_id}"

            content_parts = [f"食材名称: {entity_name}"]

            if props.get('category'):
                content_parts.append(f"类别: {props['category']}")
            if props.get('nutrition'):
                content_parts.append(f"营养信息: {props['nutrition']}")
            if props.get('storage'):
                content_parts.append(f"储存方式: {props['storage']}")

            entity_kv=EntityKeyValue(
                entity_name=entity_name,
                index_keys=[entity_name],
                value_content="\n".join(content_parts),
                entity_type="Ingredient",
                metadata={
                    "node_id":entity_id,
                    "properties":props
                }
            )

            self.entity_kv_store[entity_id]=entity_kv
            self.key_to_entity[entity_name].append(entity_id)

        # 处理步骤实体
        for step in steps:
            entity_id=step.node_id
            props = step.properties if hasattr(step, 'properties') else {}
            entity_name=props.get("name") or f"步骤_{entity_id}"

            content_parts = [f"步骤名称: {entity_name}"]

            if props.get('description'):
                content_parts.append(f"步骤描述: {props['description']}")
            if props.get('order'):
                content_parts.append(f"步骤顺序: {props['order']}")
            if props.get('technique'):
                content_parts.append(f"技巧: {props['technique']}")
            if props.get('time'):
                content_parts.append(f"时间: {props['time']}")

            entity_kv=EntityKeyValue(
                entity_name=entity_name,
                index_keys=[entity_name],
                value_content="\n".join(content_parts),
                entity_type="Step",
                metadata={
                    "node_id":entity_id,
                    "properties":props
                }
            )

            self.entity_kv_store[entity_id]=entity_kv
            self.key_to_entity[entity_name].append(entity_id)

        logger.info(f"创建实体键值对完成，共创建{len(self.entity_kv_store)}个实体")
        return self.entity_kv_store


    
    def create_relation_kv(self,relations:List[Tuple[str,str,str]])->RelationKeyValue:

        for i,(source_id,relation_type,target_id) in enumerate(relations):
            relation_id=f"rel_{i}_{source_id}_{target_id}"

            source_entity=self.entity_kv_store.get(source_id)
            target_entity=self.entity_kv_store.get(target_id)

            if source_entity is None or target_entity is None:
                logger.warning(f"实体{source_id}或{target_id}不存在，跳过关系{relation_id}")
                continue
                

            content_parts = [
                f"关系类型: {relation_type}",
                f"源实体: {source_entity.entity_name} ({source_entity.entity_type})",
                f"目标实体: {target_entity.entity_name} ({target_entity.entity_type})"
            ]
            
            # 生成多个索引键（包含全局主题）
            index_keys = self._generate_relation_index_keys(
                source_entity, target_entity, relation_type
            )
            
            # 创建关系键值对
            relation_kv = RelationKeyValue(
                relation_id=relation_id,
                index_keys=index_keys,
                value_content='\n'.join(content_parts),
                relation_type=relation_type,
                source_entity=source_id,
                target_entity=target_id,
                metadata={
                    "source_name": source_entity.entity_name,
                    "target_name": target_entity.entity_name,
                    "created_from_graph": True
                }
            )

    

    def _generate_relation_index_keys(self, source_entity, target_entity, relation_type):
        keys=[relation_type]

        if relation_type == "REQUIRES":
            # 菜谱-食材关系的主题键
            keys.extend([
                "食材搭配",
                "烹饪原料",
                f"{source_entity.entity_name}_食材",
                target_entity.entity_name
            ])
        elif relation_type == "HAS_STEP":
            # 菜谱-步骤关系的主题键
            keys.extend([
                "制作步骤",
                "烹饪过程",
                f"{source_entity.entity_name}_步骤",
                "制作方法"
            ])
        elif relation_type == "BELONGS_TO_CATEGORY":
            # 分类关系的主题键
            keys.extend([
                "菜品分类",
                "美食类别",
                target_entity.entity_name
            ]) 
        

        if getattr(self.config,"enable_llm_relation_keys",False):
            enhanced_keys=self._llm_enhance_relation_index_keys(source_entity,target_entity,relation_type)
            keys.extend(enhanced_keys)
        

        return list(set(keys))


    def _llm_enhance_relation_index_keys(self,source_entity,target_entity,relation_type):

        prompt = f"""
        分析以下实体关系，生成相关的主题关键词：
        
        源实体: {source_entity.entity_name} ({source_entity.entity_type})
        目标实体: {target_entity.entity_name} ({target_entity.entity_type})
        关系类型: {relation_type}
        
        请生成3-5个相关的主题关键词，用于索引和检索。
        返回JSON格式：{{"keywords": ["关键词1", "关键词2", "关键词3"]}}
        """

        try:
            result=self.llm_client.invoke([{"role":"user","content":prompt}])
            return result['keywords']
            
            
        except Exception as e:
            logger.error(f"LLM调用失败: {str(e)}")
            return []


    def deduplicate_entities_and_relations(self):


        name_to_entities=defaultdict(list)
        for entity_id,entity_kv in self.entity_kv_store.items():
            name_to_entities[entity_kv.entity_name].append(entity_id)

        entities_to_remove=[]

        for name,entity_ids in name_to_entities.items():
            if len(entity_ids)>1:
                primary_id=entity_ids[0]
                primary_entity=self.entity_kv_store[primary_id]

                for entity_id in entity_ids[1:]:
                    duplicate_entity=self.entity_kv_store[entity_id]

                    primary_entity.value_content+=f"\n\n补充信息{duplicate_entity.value_content}"

                    entities_to_remove.append(entity_id)

        for entity_id in entities_to_remove:
            del self.entity_kv_store[entity_id]

        logger.info(f"去重完成，共移除{len(entities_to_remove)}个实体")

        
        relation_signature_to_id=defaultdict(list)
        for relation_id,relation_kv in self.relation_kv_store.items():
            signature=f"{relation_kv.source_entity}_{relation_kv.relation_type}_{relation_kv.target_entity}"
            relation_signature_to_id[signature].append(relation_id)

        relations_to_remove=[]

        for signature,relation_ids in relation_signature_to_id.items():
            if len(relation_ids)>1:
                primary_id=relation_ids[0]
                primary_relation=self.relation_kv_store[primary_id]

                for relation_id in relation_ids[1:]:
                    duplicate_relation=self.relation_kv_store[relation_id]

                    primary_relation.value_content+=f"\n\n补充信息{duplicate_relation.value_content}"

                    relations_to_remove.append(relation_id)

        for relation_id in relations_to_remove:
            del self.relation_kv_store[relation_id]


        self._rebuild_key_mapping()

        logger.info(f"去重完成，共移除{len(relations_to_remove)}个关系")


    def _rebuild_key_mapping(self):
        self.key_to_entity.clear()
        self.key_to_relation.clear()

        for entity_id,entity_kv in self.entity_kv_store.items():
            for key in entity_kv.index_keys:
                if key not in self.key_to_entity:
                    self.key_to_entity[key]=[]
                self.key_to_entity[key].append(entity_id)

        for relation_id,relation_kv in self.relation_kv_store.items():
            for key in relation_kv.index_keys:
                if key not in self.key_to_relation:
                    self.key_to_relation[key]=[]
                self.key_to_relation[key].append(relation_id)

        logger.info("键映射重建完成")

    

    def get_entity_by_key(self,key:str)->List[EntityKeyValue]:
        entity_ids=self.key_to_entity.get(key,[])
        return [self.entity_kv_store[entity_id] for entity_id in entity_ids if entity_id in self.entity_kv_store]

    def get_relation_by_key(self,key:str)->List[RelationKeyValue]:
        relation_ids=self.key_to_relation.get(key,[])
        return [self.relation_kv_store[relation_id] for relation_id in relation_ids if relation_id in self.relation_kv_store]
        
                    


        
    def get_statistics(self) -> Dict[str, Any]:
        """获取键值对存储统计信息"""
        return {
            "total_entities": len(self.entity_kv_store),
            "total_relations": len(self.relation_kv_store),
            "total_entity_keys": sum(len(kv.index_keys) for kv in self.entity_kv_store.values()),
            "total_relation_keys": sum(len(kv.index_keys) for kv in self.relation_kv_store.values()),
            "entity_types": {
                "Recipe": len([kv for kv in self.entity_kv_store.values() if kv.entity_type == "Recipe"]),
                "Ingredient": len([kv for kv in self.entity_kv_store.values() if kv.entity_type == "Ingredient"]),
                "CookingStep": len([kv for kv in self.entity_kv_store.values() if kv.entity_type == "CookingStep"])
            }
        } 
            


                
                
            
        



