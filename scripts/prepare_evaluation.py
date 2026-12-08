"""Freeze one configured retrieval route; reference answers never enter model messages."""
import argparse,hashlib,json,os
from pathlib import Path
import httpx
from dotenv import load_dotenv
from app.retrieval import ROOT,Retriever,read_jsonl
from app.prompting import SYSTEM_PROMPT,evidence_message

def prepare(mode):
    load_dotenv(ROOT/'.env');f=ROOT/'data/evaluation/qa';f.mkdir(parents=True,exist_ok=True)
    references=[{'id':r['id'],'question':r['question'],'reference':r['answer'],'split':'test','source_line':r['source_line']} for r in read_jsonl(ROOT/'data/processed/test.jsonl')]
    assert len(references)==2218
    def save(path,text):
        if path.exists():assert path.read_text(encoding='utf-8')==text,'Existing frozen run differs; use a new checkout.'
        else:path.write_text(text,encoding='utf-8',newline='\n')
    save(f/'references.jsonl',''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in references))
    path=f/f'inputs-{mode.replace("_","-")}.jsonl'
    if path.exists():raise RuntimeError('Inputs already frozen; restore/audit them or use a clean run directory.')
    retrieval=Retriever();threshold=.57 if mode in ('dense','hybrid') else 0
    with httpx.Client(timeout=90,trust_env=False) as client,path.with_suffix('.part').open('w',encoding='utf-8',newline='\n') as stream:
        for row in references:
            hits=[s for s in retrieval.search(row['question'],5,mode=mode) if s['score']>=threshold]
            while True:
                messages=[{'role':'system','content':SYSTEM_PROMPT},{'role':'user','content':evidence_message(row['question'],hits)}]
                reply=client.post('http://127.0.0.1:8000/tokenize',json={'model':'Qwen/Qwen3.5-9B','messages':messages,'add_generation_prompt':True,'chat_template_kwargs':{'enable_thinking':False}});reply.raise_for_status();tokens=reply.json()['count']
                if tokens<=4096:break
                assert len(hits)>1;hits=hits[:-1]
            stream.write(json.dumps({'id':row['id'],'mode':mode,'messages':messages,'messages_sha256':hashlib.sha256(json.dumps(messages,ensure_ascii=False,sort_keys=True).encode()).hexdigest(),'sources':hits,'input_tokens':tokens,'question_preserved':True},ensure_ascii=False)+'\n')
    path.with_suffix('.part').replace(path)
    protocol={'mode':mode,'top_k':5,'candidates':24,'min_score':threshold,'temperature':0,'seed':42,'thinking':False,'input_budget':4096,'output_budget':4096,'test_questions':2218,'reference_answers_in_prompt':False}
    save(f/f'protocol-{mode.replace("_","-")}.json',json.dumps(protocol,ensure_ascii=False,indent=2))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=['dense','hybrid','bm25_rerank'],required=True);prepare(parser.parse_args().mode)
