from pathlib import Path
import json
import os
import time
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModel

root=Path(__file__).resolve().parents[1]
model_path=os.getenv('BGE_MODEL_PATH', str(root.parent/'models/bge-small-zh-v1.5'))
out=root/'data/index-bge';out.mkdir(parents=True,exist_ok=True)
rows=[json.loads(line) for line in (root/'data/processed/train.jsonl').open(encoding='utf-8')]
tokenizer=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
# Small embedding batches use only the remaining GPU memory; never alter the LLM precision.
device='cuda' if torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>1400*1024**2 else 'cpu'
model=AutoModel.from_pretrained(model_path,local_files_only=True).eval().to(device)
docs,encoded=[],[]
for row in rows:
    question_ids=tokenizer.encode(row['question'],add_special_tokens=False)[:96]
    answer=tokenizer(row['answer'],add_special_tokens=False,return_offsets_mapping=True)
    ids,offsets=answer['input_ids'],answer['offset_mapping']
    for position in range(0,len(ids),320):
        end=min(position+384,len(ids));start_char=offsets[position][0];end_char=offsets[end-1][1]
        docs.append(dict(id=f"{row['id']}-{start_char}",doc_id=row['id'],title=row['question'],
            text=row['answer'][start_char:end_char],source_url=row['source_url'],source_line=row['source_line'],start=start_char,end=end_char))
        encoded.append({'input_ids':tokenizer.build_inputs_with_special_tokens(question_ids+ids[position:end])})
        if end==len(ids):break
vectors=[];started=time.time()
for start in range(0,len(encoded),8):
    batch=tokenizer.pad(encoded[start:start+8],padding=True,return_tensors='pt').to(device)
    with torch.inference_mode():
        vector=torch.nn.functional.normalize(model(**batch).last_hidden_state[:,0],p=2,dim=1)
    vectors.append(vector.cpu().numpy())
    if start%800==0:print(f'{start}/{len(docs)} chunks',flush=True)
np.save(out/'vectors.npy',np.concatenate(vectors).astype('float32'))
with (out/'chunks.jsonl').open('w',encoding='utf-8') as f:
    for doc in docs:f.write(json.dumps(doc,ensure_ascii=False)+'\n')
manifest=dict(documents=len(rows),chunks=len(docs),dimensions=int(vectors[0].shape[1]),
    method='bge dense cosine',build_device=device,model='BAAI/bge-small-zh-v1.5',pooling='CLS, L2 normalized',
    chunk_tokens=384,overlap_tokens=64,title_tokens_max=96,corpus_split='train',build_seconds=round(time.time()-started,2))
(out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print(json.dumps(manifest,indent=2),flush=True)
