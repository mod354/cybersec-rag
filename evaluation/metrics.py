"""Shared answer normalization and ROUGE scoring."""
import re

def normalize(text):
    # Preserve code content and array indices; remove only prose citation labels.
    parts=re.split(r'(```[\s\S]*?```|`[^`\n]*`)',text)
    for index,part in enumerate(parts):
        if index%2:parts[index]=re.sub(r'^```[^\n]*\n|```$|^`|`$','',part)
        else:
            part=re.sub(r'\[\d+\]','',part)
            part=re.sub(r'(?m)^\s*#{1,6}\s+','',part)
            parts[index]=part.replace('**','').replace('__','')
    return re.sub(r'\s+',' ',' '.join(parts)).strip()

def score(prediction,reference):
    import jieba
    from rouge_chinese import Rouge
    prediction=' '.join(t for t in jieba.lcut(normalize(prediction)) if t.strip())
    reference=' '.join(t for t in jieba.lcut(normalize(reference)) if t.strip())
    if not prediction or not reference:return {name:{key:0. for key in ('p','r','f')} for name in ('rouge-1','rouge-2','rouge-l')}
    return Rouge().get_scores(prediction,reference)[0]
