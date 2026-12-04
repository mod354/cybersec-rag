"""Freeze every independent test question and dense retrieval inputs, without test labels in prompts."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,hashlib,time,os
import httpx
from app.retrieval import ROOT,Retriever
from app.prompting import SYSTEM_PROMPT,evidence_message

def sha(value):return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
def load(split):return [json.loads(x) for x in (ROOT/f'data/processed/{split}.jsonl').read_text(encoding='utf-8').splitlines()]

def prepare():
    from dotenv import load_dotenv
    load_dotenv(ROOT/'.env')
    out=ROOT/'data/evaluation/qa';out.mkdir(parents=True,exist_ok=True)
    reports=ROOT/'reports/evaluation';reports.mkdir(parents=True,exist_ok=True)
    train,dev,test=load('train'),load('dev'),load('test')
    assert (len(train),len(dev),len(test))==(17405,2171,2218)
    sets=[{r['id'] for r in rows} for rows in (train,dev,test)]
    assert not(sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
    references=[{'id':r['id'],'question':r['question'],'reference':r['answer'],'split':'test','source_line':r['source_line']} for r in test]
    encoded=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in references)
    path=out/'references.jsonl'
    if path.exists():assert path.read_text(encoding='utf-8')==encoded
    else:path.write_text(encoded,encoding='utf-8',newline='\n')
    retriever=Retriever(ROOT/'data/index-bge');assert not sets[2]&{r['doc_id'] for r in retriever.docs}
    params={'dataset_test_cases':2218,'top_k':5,'min_score':.57,'temperature':0,'seed':42,'max_output_tokens':4096,
        'physical_model_context':34816,'frozen_prompt_budget':4096,'thinking':False,
        'modes':['dense'],'normalization':'Jieba + ROUGE-Chinese; same Markdown/citation cleanup on prediction/reference',
        'test_answers_used_for_training':False,'source_index_corpus':'complete train split only'}
    protocol={'parameters':params,'references_sha256':hashlib.sha256(encoded.encode()).hexdigest(),
        'source_audit':json.loads((ROOT/'data/processed/audit.json').read_text()),
        'index_manifest':retriever.manifest,'system_prompt_sha256':hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()}
    p=out/'protocol.json'
    if p.exists():assert json.loads(p.read_text())==protocol
    else:p.write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    if all((out/f'inputs-{mode}.jsonl').exists() for mode in params['modes']):return
    client=httpx.Client(timeout=90,trust_env=False)
    def one(row):
        result={}
        for mode in ('dense',):
            sources=[s for s in retriever.search(row['question'],5,mode=mode) if s['score']>=.57]
            while True:
                messages=[{'role':'system','content':SYSTEM_PROMPT},{'role':'user','content':evidence_message(row['question'],sources)}]
                response=client.post('http://127.0.0.1:8000/tokenize',json={'model':'Qwen/Qwen3.5-9B','messages':messages,
                    'add_generation_prompt':True,'chat_template_kwargs':{'enable_thinking':False}})
                response.raise_for_status();tokens=int(response.json()['count'])
                if tokens<=4096:break
                if len(sources)<=1:raise RuntimeError(f'Question cannot fit the common input budget: {row["id"]}')
                sources=sources[:-1]
            result[mode]={'id':row['id'],'mode':mode,'messages':messages,'messages_sha256':sha(messages),
                'sources':sources,'input_tokens':tokens,'question_preserved':True}
        return result
    handles={mode:(out/f'inputs-{mode}.jsonl.part').open('w',encoding='utf-8',newline='\n') for mode in ('dense',)}
    start=time.time()
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for i,result in enumerate(pool.map(one,test),1):
                for mode in ('dense',):handles[mode].write(json.dumps(result[mode],ensure_ascii=False)+'\n')
                if i%100==0:
                    for stream in handles.values():stream.flush()
                    state={'phase':'freezing_test_inputs','completed':i,'total':2218,'seconds':time.time()-start}
                    (reports/'prepare-progress.json').write_text(json.dumps(state));print(json.dumps(state),flush=True)
    finally:
        for stream in handles.values():stream.close()
        client.close()
    for mode in ('dense',):
        part=out/f'inputs-{mode}.jsonl.part'
        assert len(part.read_text(encoding='utf-8').splitlines())==2218
        part.replace(out/f'inputs-{mode}.jsonl')
    manifest={'protocol_sha256':sha(protocol),'test_cases':2218,'train_cases':17405,'dev_cases':2171,
        'index_test_overlap':0,'all_questions_preserved':True,
        'inputs':{mode:hashlib.sha256((out/f'inputs-{mode}.jsonl').read_bytes()).hexdigest() for mode in ('dense',)}}
    (reports/'frozen-input-manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps({'phase':'all_test_inputs_frozen',**manifest}),flush=True)

if __name__=='__main__':prepare()
