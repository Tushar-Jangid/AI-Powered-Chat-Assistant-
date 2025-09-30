import os
import faiss
import pandas as pd
import numpy as np
import pickle
from sentence_transformers import SentenceTransformer
from typing import List,Tuple

emb_model_name = "all-MiniLM-L6-v2"
def  ensure_dir(path: str):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

def load_embedder(model_name: str = emb_model_name):
    return SentenceTransformer(model_name)
    
def emb_texts(embedder:SentenceTransformer,texts:List[str],batch_size:int=64)->np.ndarray:
    embs = embedder.encode(texts,batch_size=batch_size,show_progress_bar=True,convert_to_numpy=True)
    norms = np.linalg.norm(embs,axis=1,keepdims=True)
    norms[norms==0] = 1e-9
    embs = embs / norms
    return embs.astype('float32')

def build_faiss_index(embs:np.ndarray)->faiss.IndexFlatIP:
    dim = embs.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embs)
    return index

def save_faiss_index(index:faiss.Index,path:str):
    faiss.write_index(index,path)

def load_faiss_index(path:str)->faiss.Index:
    return faiss.read_index(path)

def save_mapping(df:pd.DataFrame,path:str):
    df.to_csv(path,index=False)

def load_mapping(path:str)->pd.DataFrame:
    return pd.read_csv(path)    

def save_pickle(obj:object,path:str):
    with open(path,'wb') as f:
        pickle.dump(obj,f)

def load_pickle(path:str):
    with open(path,'rb') as f:
        return pickle.load(f)
    
def topk_search(index:faiss.Index,query_embs:np.ndarray,k:int=5)->Tuple[np.ndarray,np.ndarray]:
    D, I = index.search(query_embs, k)
    return D,I
