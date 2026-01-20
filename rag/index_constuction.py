import logging
from typing import List
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class IndexConstructionModule:
    def __init__(self,model_name:str,index_path:str):
        self.model_name=model_name
        self.index_path=index_path
        self.embeddings=None
        self.vectorstore=None
        self.setup_embeddings()
    

    def setup_embeddings(self):
        self.embeddings=HuggingFaceEmbeddings(
            model_name=self.model_name,
            model_kwargs={
                "device":"cpu"
            },
            encode_kwargs={
                "normalize_embeddings":True
            }
        )

        logger.info(f"Setup embeddings for model {self.model_name}")

    
    def build_vector_index(self,chunks:List[Document]):


        if not chunks:
            raise ValueError("Chunks not provided. Call chunk_documents() first.")
        
        self.vectorstore=FAISS.from_documents(chunks,self.embeddings)
        
        logger.info(f"Built vector index at {self.index_path}")
        
        return self.vectorstore

    
    def add_documents(self,new_chunks:List[Document]):
        if not self.vectorstore:
            raise ValueError("Vector store not initialized. Call build_vector_index() first.")
        
        self.vectorstore.add_documents(new_chunks)
        
        logger.info(f"Added {len(new_chunks)} documents to vector store")
        
        return self.vectorstore

    

    def save_index(self):
        if not self.vectorstore:
            raise ValueError("Vector store not initialized. Call build_vector_index() first.")
        
        Path(self.index_path).parent.mkdir(parents=True,exist_ok=True)
        self.vectorstore.save_local(self.index_path)
        
        logger.info(f"Saved vector index to {self.index_path}")
        
        return self.vectorstore

    

    def load_index(self):
        if not self.embeddings:
            self.setup_embeddings()
        

        if not Path(self.index_path).exists():
            raise ValueError(f"Index file {self.index_path} does not exist.")

        
        try:
            self.vectorstore=FAISS.load_local(self.index_path,self.embeddings,allow_dangerous_deserialization=True)
            logger.info(f"Loaded vector index from {self.index_path}")
            return self.vectorstore
        except Exception as e:
            logger.error(f"Failed to load vector index from {self.index_path}: {str(e)}")
            raise
    
    
    def similarity_search(self,query:str,k:int=4):
        if not self.vectorstore:
            raise ValueError("Vector store not initialized. Call load_index() first.")
        
        results=self.vectorstore.similarity_search(query,k=k)
        logger.info(f"Similarity search for query: {query}")
        return results
        