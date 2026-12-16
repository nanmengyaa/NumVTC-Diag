"""Number-level errors, preserving raw output character spans for confidence."""
from p4_common import *
from rapidfuzz.distance import Levenshtein
import argparse

def pair(a,b):
 matches={};inserted=[]
 for tag,i,j,k,l in Levenshtein.opcodes(a,b):
  if tag in ['equal','replace']:
   for x,y in zip(range(i,j),range(k,l)):matches[x]=y
   inserted.extend(range(k+min(j-i,l-k),l))
  elif tag=='insert':inserted.extend(range(k,l))
 return matches,inserted

def numeric_alignment(truth,output,table=False):
 aa=list(NUMBER.finditer(truth));bb=list(NUMBER.finditer(output))
 if table:return aa,bb,*pair([x.group() for x in aa],[x.group() for x in bb])
 # First align whitespace words. Within unequal word blocks align characters,
 # carrying their offsets back to the unnormalized text. Digits are then linked
 # using character overlap, not an independent global numeric-sequence match.
 aw=list(re.finditer(r'\S+',truth));bw=list(re.finditer(r'\S+',output));charlinks={}
 for tag,i,j,k,l in Levenshtein.opcodes([m.group() for m in aw],[m.group() for m in bw]):
  if tag not in ['equal','replace'] or i==j or k==l:continue
  sa,ea=aw[i].start(),aw[j-1].end();sb,eb=bw[k].start(),bw[l-1].end()
  if tag=='equal':
   for u,v in zip(range(i,j),range(k,l)):
    for off in range(len(aw[u].group())):charlinks[aw[u].start()+off]=bw[v].start()+off
  else:
   local,_=pair(truth[sa:ea],output[sb:eb])
   charlinks.update({sa+x:sb+y for x,y in local.items()})
 used=set();mapping={}
 for i,m in enumerate(aa):
  mapped={charlinks[c] for c in range(m.start(),m.end()) if c in charlinks}
  ranked=sorted(((len(mapped.intersection(range(q.start(),q.end()))),j) for j,q in enumerate(bb) if j not in used),key=lambda x:(-x[0],x[1]))
  if ranked and ranked[0][0]>0:mapping[i]=ranked[0][1];used.add(ranked[0][1])
 return aa,bb,mapping,[j for j in range(len(bb)) if j not in used]

def confidence(tokens,span):
 selected=[t for t in tokens if t['char_span'][0]<span[1] and t['char_span'][1]>span[0]]
 assert selected,('uncovered output numeric span',span)
 import math
 return dict(min_probability=min(t['probability'] for t in selected),mean_log_probability=sum(t['log_probability'] for t in selected)/len(selected),n_tokens=len(selected))

def analyze(page,result):
 truth=Path(page['truth']).read_text();output=result['text']
 aa,bb,mapping,inserted=numeric_alignment(truth,output,page['kind']=='table')
 assert len(aa)==len(page['numbers'])
 digits=[]
 for i,m in enumerate(aa):
  rec=dict(index=i,truth=m.group(),row=page['numbers'][i]['row'],y=page['numbers'][i]['y'])
  if i not in mapping:rec.update(status='deletion',output=None,output_span=None)
  else:
   pred=bb[mapping[i]];value=pred.group();status='correct' if value==m.group() else 'format_substitution' if fmt_number(value)==fmt_number(m.group()) else 'other_substitution'
   rec.update(status=status,output=value,output_span=list(pred.span()),**confidence(result['tokens'],pred.span()))
  digits.append(rec)
 rows={d['row'] for d in digits};deleted_rows={row for row in rows if all(d['status']=='deletion' for d in digits if d['row']==row)}
 for d in digits:
  if d['status']=='deletion':d['deletion_kind']='whole_row' if d['row'] in deleted_rows else 'scattered'
 text_a,text_b=norm(truth),norm(output);words_a,words_b=text_a.split(),text_b.split()
 return dict(key=result['key'],model=result['model'],mode=result['mode'],prompt_kind=result['prompt_kind'],kind=page['kind'],page_id=page['id'],index=page['index'],cer_edits=Levenshtein.distance(text_a,text_b),n_truth_chars=len(text_a),wer_edits=Levenshtein.distance(words_a,words_b),n_truth_words=len(words_a),numbers=digits,n_truth_numbers=len(digits),n_output_numbers=len(bb),n_inserted_numbers=len(inserted),inserted_numbers=[dict(text=bb[j].group(),span=list(bb[j].span()),**confidence(result['tokens'],bb[j].span())) for j in inserted],n_whole_rows_deleted=len(deleted_rows),n_whole_cells_deleted=sum(d['status']=='deletion' for d in digits) if page['kind']=='table' else None,runaway=result['runaway'],repeat_31gram=result['repeat_31gram'],length_over2x=result['length_over2x'],truncated=result['truncated'],seconds=result['seconds'])

def main():
 verify();pages={p['id']:p for p in read(OUT/'p4_pages.jsonl')}
 with (OUT/'p4_aligned_deepseek.jsonl').open('w',encoding='utf-8') as f:
  n=0
  for line in (OUT/'p4_outputs_deepseek.jsonl').open():
   r=json.loads(line);page=pages[r['page_id']];a=analyze(page,r)
   if page['kind']!='table':
    a.update(pair=page['pair'],split=page['split'])
    for d,meta in zip(a['numbers'],page['numbers']):
     d.update(original=meta['original'],replacement=meta['replacement'],type=meta['type'])
   f.write(json.dumps(a,ensure_ascii=False,allow_nan=False)+'\n');n+=1
 assert n==1560;print('ALIGNED',n,flush=True)

if __name__=='__main__':main()
