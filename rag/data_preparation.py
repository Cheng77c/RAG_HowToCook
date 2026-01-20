import logging
import hashlib
from pathlib import Path
from typing import List, Dict, Any

from langchain_text_splitters import MarkdownHeaderTextSplitter
from langchain_core.documents import Document
from pathlib import Path
import uuid

logger = logging.getLogger(__name__)



class DataPreparationModule:

    CATEGORY_MAPPING = {
        'meat_dish': '荤菜',
        'vegetable_dish': '素菜',
        'soup': '汤品',
        'dessert': '甜品',
        'breakfast': '早餐',
        'staple': '主食',
        'aquatic': '水产',
        'condiment': '调料',
        'drink': '饮品'
    }
    CATEGORY_LABELS = list(set(CATEGORY_MAPPING.values()))
    DIFFICULTY_LABELS = ['非常简单', '简单', '中等', '困难', '非常困难']

    def __init__(self,data_path:str):
        self.data_path =data_path
        self.documents:List[Document] = []
        self.chunks:List[Document] = []
        self.parent_child_map:Dict[str,str] = {}

    def load_documents(self):
        documents=[]
        data_path_obj=Path(self.data_path)
        for m_file in data_path_obj.rglob("*.md"):
            with open(m_file,"r",encoding="utf-8") as f:
                content=f.read()
            
            try:
                data_root=Path(self.data_path).resolve()
                relative_path=Path(m_file).resolve().relative_to(data_root).as_posix()
            except ValueError:
                relative_path=Path(m_file).as_posix()

            parent_id=hashlib.md5(relative_path.encode("utf-8")).hexdigest()

            doc=Document(
                page_content=content,
                metadata={
                    "source":str(m_file),
                    "parent_id":parent_id,
                    "doc_type":"parent"
                }
            )

            documents.append(doc)

        for doc in documents:
            self._enhance_metadata(doc)

        
        self.documents=documents

        logger.info(f"Loaded {len(documents)} documents")

        return documents

    

    def _enhance_metadata(self,doc:Document):
        file_path=Path(doc.metadata["source"])
        path_parts=file_path.parts


        doc.metadata['category']='其他'
        for key,value in self.CATEGORY_MAPPING.items():
            if key in path_parts:
                doc.metadata['category']=value
                break


        doc.metadata['dish_name']=file_path.stem   

        content=doc.page_content

        if "★★★★★" in content:
            doc.metadata['difficulty']='非常困难'
        elif "★★★★" in content:
            doc.metadata['difficulty']='困难'
        elif "★★★★" in content:
            doc.metadata['difficulty']='中等'
        elif "★★★" in content:
            doc.metadata['difficulty']='简单'
        elif "★★" in content:
            doc.metadata['difficulty']='非常简单'
        else:
            doc.metadata['difficulty']='未知'
        
    
    @classmethod
    def get_supported_categories(cls):
        return cls.CATEGORY_LABELS
    
    @classmethod
    def get_supported_difficulties(cls):
        return cls.DIFFICULTY_LABELS
    


    def chunk_documents(self):
        
        
        if not self.documents:
            raise ValueError("Documents not loaded. Call load_documents() first.")
        

        chunks=self._markdown_header_splitter()

        for i,chunk in enumerate(chunks):
            if "chunk_index" not in chunk.metadata:
                chunk.metadata['chunk_index']=str(uuid.uuid4())
            chunk.metadata['batch_index']=i
            chunk.metadata['chunk_size']=len(chunk.page_content)
        

        self.chunks=chunks
        logger.info(f"Chunked {len(chunks)} documents")

        return chunks
            
    


        
    

    def _markdown_header_splitter(self):
        
        headers=[
                ("#", "主标题"),#菜品名称
                ("##", "副标题"),#必备原料、计算、操作等
                ("###", "三级标题"),#简易版本、复杂版本等
            ]
        

        markdown_splitter=MarkdownHeaderTextSplitter(
            headers_to_split_on=headers,
            strip_headers=False,
            )
        
        all_chunks=[]


        for doc in self.documents:
            try:
                content_preview=doc.page_content[:200]
                has_headers=any(line.strip().startswith("#") for line in content_preview.splitlines())
                if not has_headers:
                    logger.warning(f"Document {doc.metadata['source']} does not have headers. Skipping.")
                    logger.debug(f"Content preview: {content_preview}")
                    continue
                
                chunks=markdown_splitter.split_text(doc.page_content)

                if len(chunks)<=1:
                    logger.warning(f"Document {doc.metadata['source']} does not have enough chunks. Skipping.")
                    logger.debug(f"Content preview: {content_preview}")
                    continue
                
                parent_id=doc.metadata['parent_id']
                for i,chunk in enumerate(chunks):
                    child_id=str(uuid.uuid4())
                    chunk.metadata.update(doc.metadata)
                    chunk.metadata.update({
                        "child_id":child_id,
                        "parent_id":parent_id,
                        "doc_type":"child",
                        "chunk_index":i
                    })

                    self.parent_child_map[parent_id]=child_id
                
                all_chunks.extend(chunks)


            except Exception as e:
                logger.error(f"Failed to process document {doc.metadata['source']}: {str(e)}")
                all_chunks.append(doc)
        

        logger.info(f"Chunked {len(all_chunks)} documents")
        return all_chunks


    def get_parent_documents(self,child_chunks:List[Document]):

        parent_relevance={}
        parent_docs_map={}
        for chunk in child_chunks:
            parent_id=chunk.metadata['parent_id']
            parent_relevance[parent_id]=parent_relevance.get(parent_id,0)+1

            if parent_id not in parent_docs_map:
                for doc in self.documents:
                    if doc.metadata['parent_id']==parent_id:
                        parent_docs_map[parent_id]=doc
                        break
        

        sorted_parents_ids=sorted(parent_relevance.keys(),key=lambda x:parent_relevance[x],reverse=True)


        # 去重
        parent_docs=[]
        for parent_id in sorted_parents_ids:
            if parent_id not in parent_docs:
                parent_docs.append(parent_docs_map[parent_id])


        parent_info=[]
        for doc in parent_docs:
            dish_name=doc.metadata['dish_name']
            parent_id=doc.metadata['parent_id']
            relevance=parent_relevance[parent_id]
            parent_info.append({
                "dish_name":dish_name,
                "parent_id":parent_id,
                "relevance":relevance
            })

        logger.info(f"Found {len(parent_docs)} parent documents:")
        for info in parent_info:
            logger.info(f"{info['dish_name']} ({info['parent_id']}) - Relevance: {info['relevance']}")
            
        
        return parent_docs


    def filter_documents_by_category(self,category:str):
        return [doc for doc in self.documents if doc.metadata['category']==category]
    

    def filter_documents_by_difficulty(self,difficulty:str):
        return [doc for doc in self.documents if doc.metadata['difficulty']==difficulty]

    
    def get_statistics(self):
        if not self.documents:
            return {}
        

        category_stats={}
        difficulty_stats={}

        for doc in self.documents:
            category=doc.metadata['category']
            difficulty=doc.metadata['difficulty']
            category_stats[category]=category_stats.get(category,0)+1
            difficulty_stats[difficulty]=difficulty_stats.get(difficulty,0)+1
        
        return {
            "total_documents":len(self.documents),
            "total_chunks":len(self.chunks),
            "category_stats":category_stats,
            "difficulty_stats":difficulty_stats,
            "avg_chunk_size":sum(len(chunk.page_content) for chunk in self.chunks)/len(self.chunks)
        }
    

    def export_metadata(self,output_path:str):
        import json

        metadata_list=[]

        for doc in self.documents:
            metadata_list.append({
                "source":doc.metadata['source'],
                "category":doc.metadata['category'],
                "difficulty":doc.metadata['difficulty'],
                "dish_name":doc.metadata['dish_name'],
                "content_length":len(doc.page_content)
            })
        
        with open(output_path,'w',encoding='utf-8') as f:
            json.dump(metadata_list,f,ensure_ascii=False,indent=4)
        

        logger.info(f"Exported metadata to {output_path}")





            
        
            