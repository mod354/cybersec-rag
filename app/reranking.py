"""CPU cross-encoder service; generation GPU stays dedicated to the LLM."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
import torch
from transformers import AutoModelForSequenceClassification,AutoTokenizer
from fastapi import FastAPI
from pydantic import BaseModel,Field

torch.set_num_threads(int(os.getenv('RERANK_THREADS','4')))
path=os.getenv('RERANK_MODEL_PATH',str(Path(__file__).resolve().parents[2]/'models/bge-reranker-base'))
tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
model=AutoModelForSequenceClassification.from_pretrained(path,local_files_only=True).eval().to('cpu')
app=FastAPI(title='BGE reranking')
class RerankRequest(BaseModel):
    query:str=Field(min_length=1,max_length=4000)
    documents:list[str]=Field(min_length=1,max_length=64)
@app.post('/rerank')
def rerank(request:RerankRequest):
    scores=[]
    for position in range(0,len(request.documents),4):
        pairs=[[request.query,document[:3000]] for document in request.documents[position:position+4]]
        batch=tokenizer(pairs,padding=True,truncation=True,max_length=512,return_tensors='pt')
        with torch.inference_mode():logits=model(**batch).logits.view(-1).float()
        scores.extend(logits.tolist())
    return {'scores':scores,'model':'BAAI/bge-reranker-base'}
