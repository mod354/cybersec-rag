"""Query-focused windows for long retrieved passages, retaining source numbering."""
import math
import re
from collections import Counter


def terms(text):
    text=text.lower()
    words=re.findall(r'[a-z0-9]+(?:[-_.][a-z0-9]+)*',text)
    for run in re.findall(r'[\u4e00-\u9fff]+',text):
        words.extend(run[i:i+2] for i in range(len(run)-1))
    return set(words)


def focus_text(question,text,max_chars=1800,window_chars=420):
    if len(text)<=max_chars:return text
    # Line boundaries preserve record identity; wrap long prose with overlap.
    spans=[];offset=0
    for line in text.splitlines(keepends=True):
        if len(line)<=window_chars:spans.append((offset,offset+len(line)))
        else:
            for start in range(0,len(line),window_chars-80):
                spans.append((offset+start,offset+min(start+window_chars,len(line))))
        offset+=len(line)
    query=terms(question)
    token_sets=[terms(text[start:end]) for start,end in spans]
    frequencies=Counter(t for tokens in token_sets for t in tokens)
    count=len(spans)
    ranked=sorted(range(count),key=lambda i:(-sum(math.log1p(count/frequencies[t]) for t in query&token_sets[i]),i))
    selected=[];used=0
    for index in ranked:
        start,end=spans[index]
        if used+end-start>max_chars:continue
        selected.append(index);used+=end-start
        if used>=max_chars-window_chars:break
    return '\n[…片段省略…]\n'.join(text[spans[i][0]:spans[i][1]].strip() for i in sorted(selected))


def focus_sources(question,sources,max_chars=1800):
    return [{**source,'text':focus_text(question,source['text'],max_chars)} for source in sources]
