
import logging
from typing import List, Dict, Any

from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class RetrievalOptimizationModule:
    def __init__(self,vectorstore:FAISS,chunks:List[Document]):
        self.vectorstore=vectorstore
        self.chunks=chunks
        self.setup_retriever()
        
    def setup_retriever(self):

        self.vector_retriever=self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={
                "k":5
            }
        )


        self.bm25_retriever=BM25Retriever.from_documents(
            self.chunks,
            k=5
        )
        
    def hybrid_retriever(self,query:str,top_k:int=3):
        vector_results=self.vector_retriever.invoke(query)
        bm25_results=self.bm25_retriever.invoke(query)
        
        rerank_docs=self._rrf_rerank(vector_results,bm25_results)

        return rerank_docs[:top_k]

    def hybrid_search(self, query: str, top_k: int = 3):
        """Alias for hybrid_retriever to match main.py template"""
        return self.hybrid_retriever(query, top_k)



    def _rrf_rerank(self,vector_docs,bm25_docs,k:int=3):

        doc_scores={}
        doc_objects={}


        for rank,doc in enumerate(vector_docs):
            doc_id=hash(doc.page_content)
            doc_objects[doc_id]=doc


            rrf_rank=1.0/(k+rank+1)
            doc_scores[doc_id]=doc_scores.get(doc_id,0)+rrf_rank

        for rank,doc in enumerate(bm25_docs):
            doc_id=hash(doc.page_content)
            doc_objects[doc_id]=doc

            rrf_rank=1.0/(k+rank+1)
            doc_scores[doc_id]=doc_scores.get(doc_id,0)+rrf_rank

        sorted_docs=sorted(doc_scores.items(),key=lambda x:x[1],reverse=True)


        rerank_docs=[]

        for doc_id,final_score in sorted_docs:
            if doc_id in doc_objects:
                rerank_docs.append(doc_objects[doc_id])
                doc.metadata['rrf_score']=final_score
                
        return rerank_docs


    
    def metadata_filter_search(self,query:str,metadata_filter:Dict[str,str],k:int=3):

        docs=self.hybrid_retriever(query,k*3)

        filtered_docs=[]

        for doc in docs:
            match=True
            for key,value in metadata_filter.items():
                if key in doc.metadata and doc.metadata[key] == value:
                    continue
                else:
                    match=False
                    break
            if match:
                filtered_docs.append(doc)
                if len(filtered_docs) >= k:
                    break
        
        return filtered_docs

    def metadata_filtered_search(self, query: str, metadata_filter: Dict[str, str], top_k: int = 3):
        """Alias for metadata_filter_search to match main.py template"""
        return self.metadata_filter_search(query, metadata_filter, k=top_k)

    
        
        
    

          
        