import logging
import json
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

from neo4j import GraphDatabase
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


@dataclass
class GraphNode:
    node_id:str
    labels:List[str]
    properties:Dict[str,Any]
    name:str


@dataclass
class GraphRelationship:
    start_node_id:str
    end_node_id:str
    relationship_type:str
    properties:Dict[str,Any]


class GraphDataPreparationModule:
    def __init__(self,neo4j_uri:str,neo4j_user:str,neo4j_password:str,database:str):
        self.neo4j_uri=neo4j_uri
        self.neo4j_user=neo4j_user
        self.neo4j_password=neo4j_password
        self.database=database
        self.driver=None
        self.documents:List[Document]=[]
        self.chunks:List[Document]=[]
        self.recipes:List[GraphNode]=[]
        self.ingredients:List[GraphNode]=[]
        self.steps:List[GraphNode]=[]
        self._connect()

    def _connect(self):
        try:
            self.driver=GraphDatabase.driver(self.neo4j_uri,auth=(self.neo4j_user,self.neo4j_password))
            self.driver.verify_connectivity()
            logger.info("Successfully connected to Neo4j")
        except Exception as e:
            logger.error(f"Failed to connect to Neo4j: {e}")
            raise e

    def close(self):
        if self.driver:
            self.driver.close()
            logger.info("Closed Neo4j connection")

    def load_graph_data(self) -> Dict[str,List[GraphNode]]:
        """
        从Neo4j加载图数据
        """
        with self.driver.session() as session:
            recipes_query = """
            MATCH (r:Recipe)
            WHERE r.nodeId >= '200000000'
            OPTIONAL MATCH (r)-[:BELONGS_TO_CATEGORY]->(c:Category)
            WITH r, collect(c.name) as categories
            RETURN r.nodeId as nodeId, labels(r) as labels, r.name as name, 
                   properties(r) as originalProperties,
                   CASE WHEN size(categories) > 0 
                        THEN categories[0] 
                        ELSE COALESCE(r.category, '未知') END as mainCategory,
                   CASE WHEN size(categories) > 0 
                        THEN categories 
                        ELSE [COALESCE(r.category, '未知')] END as allCategories
            ORDER BY r.nodeId
            """
            result=session.run(recipes_query)

            self.recipes=[]

            for record in result:
                properties=dict(record['originalProperties'])
                properties['mainCategory']=record['mainCategory']
                properties['allCategories']=record['allCategories']
                self.recipes.append(GraphNode(record['nodeId'],record['labels'],properties,record['name']))

            logger.info(f"Loaded {len(self.recipes)} recipes")


            ingredients_query = """
            MATCH (i:Ingredient)
            WHERE i.nodeId >= '200000000'
            RETURN i.nodeId as nodeId, labels(i) as labels, i.name as name,
                   properties(i) as properties
            ORDER BY i.nodeId
            """

            result=session.run(ingredients_query)

            self.ingredients=[]

            for record in result:
                self.ingredients.append(GraphNode(record['nodeId'],record['labels'],record['properties'],record['name']))
            
            logger.info(f"Loaded {len(self.ingredients)} ingredients")


            steps_query = """
            MATCH (s:CookingStep)
            WHERE s.nodeId >= '200000000'
            RETURN s.nodeId as nodeId, labels(s) as labels, s.name as name,
                   properties(s) as properties
            ORDER BY s.nodeId
            """

            result=session.run(steps_query)

            self.steps=[]

            for record in result:
                self.steps.append(GraphNode(record['nodeId'],record['labels'],record['properties'],record['name']))
            
            logger.info(f"Loaded {len(self.steps)} steps")

        return {
                "recipes":len(self.recipes),
                "ingredients":len(self.ingredients),
                "steps":len(self.steps)
            }
    
    def build_recipe_documents(self):
        
        documents=[]

        with self.driver.session() as session:
            for recipe in self.recipes:
                try:
                    recipe_id=recipe.node_id
                    recipe_name=recipe.name
                    

                    # 获取菜谱的相关食材
                    ingredients_query = """
                    MATCH (r:Recipe {nodeId: $recipe_id})-[req:REQUIRES]->(i:Ingredient)
                    RETURN i.name as name, i.category as category, 
                           req.amount as amount, req.unit as unit,
                           i.description as description
                    ORDER BY i.name
                    """

                    ingredients_result=session.run(ingredients_query,recipe_id=recipe_id)

                    ingredients_info=[]

                    for record in ingredients_result:
                        amount=record.get('amount',"")
                        unit=record.get('unit',"")
                        ingredients_text=f"{record['name']}"
                        if amount and unit:
                            ingredients_text=f"{record['name']} {amount}{unit}"
                        if record['description']:
                            ingredients_text=f"{ingredients_text} ({record['description']})"
                        ingredients_info.append(ingredients_text)
                        
                    
                    steps_query = """
                    MATCH (r:Recipe {nodeId: $recipe_id})-[c:CONTAINS_STEP]->(s:CookingStep)
                    RETURN s.name as name, s.description as description,
                           s.stepNumber as stepNumber, s.methods as methods,
                           s.tools as tools, s.timeEstimate as timeEstimate,
                           c.stepOrder as stepOrder
                    ORDER BY COALESCE(c.stepOrder, s.stepNumber, 999)
                    """

                    step_result=session.run(steps_query,recipe_id=recipe_id)

                    steps_info=[]

                    for record in step_result:
                        step_text=f"步骤：{record['name']}\n"
                        if record['description']:
                            step_text=f"{step_text}{record['description']}\n"
                        if record['methods']:
                            step_text=f"{step_text}方法：{record['methods']}\n"
                        if record['tools']:
                            step_text=f"{step_text}工具：{record['tools']}\n"
                        if record['timeEstimate']:
                            step_text=f"{step_text}时间：{record['timeEstimate']}\n"
                        steps_info.append(step_text)

                    content_parts=[f"#{recipe_name}"]

                    if recipe.properties.get('description'):
                        content_parts.append(f"\n##菜品描述\n{recipe.properties['description']}")
                    
                    if recipe.properties.get('cuisineType'):
                        content_parts.append(f"\n菜系：{recipe.properties['cuisineType']}")

                    if recipe.properties.get('difficulty'):
                        content_parts.append(f"\n难度：{recipe.properties['difficulty']}星")
                    
                    if recipe.properties.get('prepTime') or recipe.properties.get('cookTime'):
                        time_info=""
                        if recipe.properties.get('prepTime'):
                            time_info=f"\n准备时间：{recipe.properties['prepTime']}"
                        if recipe.properties.get('cookTime'):
                            time_info=f"\n烹饪时间：{recipe.properties['cookTime']}"
                        content_parts.append(f"\n时间信息：{time_info}")
                    
                    if ingredients_info:
                        content_parts.append(f"\n##食材信息")
                        for i,ingredient in enumerate(ingredients_info):
                            content_parts.append(f"\n###食材{i+1}\n{ingredient}")
                    
                    if steps_info:
                        content_parts.append(f"\n##烹饪步骤")
                        for i,step in enumerate(steps_info):
                            content_parts.append(f"\n###步骤{i+1}\n{step}")

                    if recipe.properties.get('tags'):
                        content_parts.append(f"\n##标签\n{'\n'.join(recipe.properties['tags'])}")
                    
                    full_content='\n'.join(content_parts)
                    
                    doc=Document(page_content=full_content,
                    metadata={"node_id":recipe_id,
                    "recipe_name":recipe_name,
                    "node_type":"Recipe",
                    "category":recipe.properties.get('category','未分类'),
                    "cuisine_type":recipe.properties.get('cuisineType','未分类'),
                    "difficulty":recipe.properties.get('difficulty','""'),
                    "prep_time":recipe.properties.get('prepTime','""'),
                    "cook_time":recipe.properties.get('cookTime','""'),
                    "servings":recipe.properties.get('servings','""'),
                    "step_count":len(steps_info),
                    "doc_type":"RecipeDocument",
                    "content_length":len(full_content)
                    })


                    documents.append(doc)

                except Exception as e:
                    logger.error(f"Error processing recipe {recipe_id}: {str(e)}")

        self.documents=documents
        logger.info(f"Loaded {len(self.documents)} documents")
        return documents

    def chunk_documents(self,chunk_size=500,chunk_overlap=50):

        if not self.documents:
            raise ValueError("Documents not loaded. Call load_documents() first.")

        chunks=[]
        chunk_id=0

        for doc in self.documents:
            content=doc.page_content

            if len(content)<=chunk_size:
                chunk=Document(page_content=content,
                metadata={
                    **doc.metadata,
                    "chunk_id":f"doc.metadata['node_id']_chunk_{chunk_id}",
                    "parent_id":doc.metadata['node_id'],
                    "chunk_index":0,
                    "chunk_size":len(content),
                    "total_chunks":1,
                    "doc_type":"chunk"
                })
                chunks.append(chunk)
                chunk_id+=1
            else:
                sections=content.split('\n##')
                if len(sections)<=1:
                    total_chunks=(len(content)-1)//(chunk_size-chunk_overlap)+1
                    for i in range(total_chunks):
                        chunk_content=content[i*(chunk_size-chunk_overlap):(i+1)*(chunk_size-chunk_overlap)]
                        chunk=Document(page_content=chunk_content,
                        metadata={
                            **doc.metadata,
                            "chunk_id":f"doc.metadata['node_id']_chunk_{chunk_id}",
                            "parent_id":doc.metadata['node_id'],
                            "chunk_index":i,
                            "chunk_size":len(chunk_content),
                            "total_chunks":total_chunks,
                            "doc_type":"chunk"
                        })
                        chunks.append(chunk)
                        chunk_id+=1
                else:
                    total_chunks=len(sections)

                    for i,section in enumerate(sections):
                        if i==0:
                            chunk_content=section
                        else:
                            chunk_content=f"##{section}"

                        chunk=Document(page_content=chunk_content,
                        metadata={
                            **doc.metadata,
                            "chunk_id":f"doc.metadata['node_id']_chunk_{chunk_id}",
                            "parent_id":doc.metadata['node_id'],
                            "chunk_index":i,
                            "chunk_size":len(chunk_content),
                            "total_chunks":total_chunks,
                            "doc_type":"chunk",
                            "section_title":section.split('\n')[0] if i>0 else "主标题"
                        })
                        chunks.append(chunk)
                        chunk_id+=1

        self.chunks=chunks
        logger.info(f"Loaded {len(self.chunks)} chunks")
        return chunks

    def get_statistics(self):
        stats={
            "total_recipes":len(self.recipes),
            "total_ingredients":len(self.ingredients),
            "total_steps":len(self.steps),
            "document_count":len(self.documents) if self.documents else 0,
            "chunk_count":len(self.chunks) if self.chunks else 0,
        }

        if self.documents:
            categories={}
            cuisines={}
            difficulties={}

            for doc in self.documents:
                category=doc.metadata.get('category','未分类')
                cuisine=doc.metadata.get('cuisine_type','未分类')
                difficulty=doc.metadata.get('difficulty','未分类')

                categories[category]=categories.get(category,0)+1
                cuisines[cuisine]=cuisines.get(cuisine,0)+1
                difficulties[difficulty]=difficulties.get(difficulty,0)+1

            stats.update({
                "categories":categories,
                "cuisines":cuisines,
                "difficulties":difficulties,
            })

            if self.chunks:
                stats["average_chunk_size"]=sum(chunk.metadata['chunk_size'] for chunk in self.chunks)/len(self.chunks)
            if self.documents:
                stats["average_document_length"]=sum(doc.metadata['content_length'] for doc in self.documents)/len(self.documents)

        return stats

    def close(self):
        if self.driver:
            self.driver.close()

    def __del__(self):
        self.close()

    
                
               


            



    