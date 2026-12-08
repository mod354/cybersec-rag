"""Isolated local reranker for the fixed retrieval comparison; no live API changes."""
from pathlib import Path
import os
import torch
from transformers import AutoTokenizer,AutoModelForSequenceClassification
from fastapi import FastAPI
from pydantic import BaseModel,Field

device='cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(4)
if device=='cuda':torch.backends.cuda.matmul.allow_tf32=False
path=Path(__file__).resolve().parents[2]/'models/bge-reranker-base'
tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
model=AutoModelForSequenceClassification.from_pretrained(path,local_files_only=True).eval().to(device)
app=FastAPI()
class Request(BaseModel):
    query:str=Field(min_length=1,max_length=4000)
    documents:list[str]=Field(min_length=1,max_length=64)
@app.get('/ready')
def ready():return {'model':'BAAI/bge-reranker-base','device':device,'precision':'float32','max_length':512}
@app.post('/rerank')
def rerank(request:Request):
    result=[]
    for i in range(0,len(request.documents),4):
        pairs=[[request.query,d[:3000]] for d in request.documents[i:i+4]]
        batch=tokenizer(pairs,padding=True,truncation=True,max_length=512,return_tensors='pt').to(device)
        with torch.inference_mode():values=model(**batch).logits.flatten().float().cpu().tolist()
        result.extend(values)
    return {'scores':result,'model':'BAAI/bge-reranker-base'}
