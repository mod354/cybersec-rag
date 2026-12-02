import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
import torch
from transformers import AutoModel, AutoTokenizer
from fastapi import FastAPI
from pydantic import BaseModel, Field

torch.set_num_threads(4)
MODEL=os.getenv('BGE_MODEL_PATH', str(Path(__file__).resolve().parents[2]/'models/bge-small-zh-v1.5'))
tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
encoder=AutoModel.from_pretrained(MODEL,local_files_only=True).eval().to('cpu')
app=FastAPI(title='Local BGE encoder')
class Query(BaseModel):
    input: str=Field(min_length=1,max_length=4000)
@app.post('/embeddings')
def embed(query:Query):
    text='为这个句子生成表示以用于检索相关文章：'+query.input
    inputs=tokenizer([text],return_tensors='pt',padding=True,truncation=True,max_length=512)
    with torch.inference_mode():
        output=torch.nn.functional.normalize(encoder(**inputs).last_hidden_state[:,0],p=2,dim=1)
    return {'data':[{'embedding':output[0].tolist()}],'model':'BAAI/bge-small-zh-v1.5'}
