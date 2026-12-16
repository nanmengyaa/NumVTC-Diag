from p4_common import *
import random,itertools,collections,json
from PIL import Image,ImageDraw,ImageFont
import matplotlib
from transformers import AutoTokenizer

SRC=(Path(__file__).resolve().parents[1] / 'ocr4')
SEED07=20261102
def number_type(s):
 if re.fullmatch(r'\d{4}',s) and 1000<=int(s)<=2099:return 'year_style'
 n=sum(c.isdigit() for c in s)
 return '1-3_digits' if n<=3 else '4_digits_other' if n==4 else '5+_digits'
def permute_number(s,rng):
 digits=[c for c in s if c.isdigit()]
 pos=[i for i,c in enumerate(s) if c.isdigit()]
 if len(set(digits))<=1 or len(digits)<=1:return s,False
 # Rejection sampling is uniform over digit permutations after filtering.
 # For short values, enumerate exactly to handle constraints without bias.
 if len(digits)<=8:
  vals=sorted(set(itertools.permutations(digits)));legal=[]
  for p in vals:
   if len(pos)>1 and p[0]=='0' and digits[0]!='0':continue
   candidate=list(s)
   for i,c in zip(pos,p):candidate[i]=c
   candidate=''.join(candidate)
   if candidate!=s:legal.append(candidate)
  if not legal:return s,False
  return rng.choice(legal),True
 for _ in range(1000):
  p=digits[:];rng.shuffle(p)
  if len(pos)>1 and p[0]=='0' and digits[0]!='0':continue
  candidate=list(s)
  for i,c in zip(pos,p):candidate[i]=c
  candidate=''.join(candidate)
  if candidate!=s:return candidate,True
 return s,False
def render(text,font,dest):
 words=text.split();lines=[];line=''
 for word in words:
  trial=(line+' '+word).strip()
  if font.getlength(trial)>1152 and line:lines.append(line);line=word
  else:line=trial
 if line:lines.append(line)
 img=Image.new('RGB',(1280,1280),'white');draw=ImageDraw.Draw(img)
 for j,line in enumerate(lines):draw.text((64,64+(j+.5)*27),line,font=font,fill='black',anchor='lm')
 return lines,img
def main():
 rng=random.Random(SEED07);root=ROOT/'p4_pages';root.mkdir(exist_ok=True)
 fontpath=Path(matplotlib.get_data_path())/'fonts/ttf/DejaVuSans.ttf';font=ImageFont.truetype(str(fontpath),20)
 tokenizer=AutoTokenizer.from_pretrained(MODEL,trust_remote_code=True,local_files_only=True)
 pairs=json.loads((SRC/'p4_results/p4_pairs.json').read_text(encoding='utf-8'))
 manifest=[];metadata=[];counts=collections.Counter();failed=[]
 for pair in pairs:
  i=pair['index'];orig_item=json.loads((SRC/'p4_pages'/f'p4_original_{i:03d}.json').read_text())
  text=Path(orig_item['truth']).read_text(encoding='utf-8');matches=list(NUMBER.finditer(text));parts=[];last=0;nums=[]
  for j,m in enumerate(matches):
   old=m.group();new,possible=permute_number(old,rng);parts.append(text[last:m.start()]);parts.append(new);last=m.end();counts['permutable' if possible else 'unpermutable']+=1
   nums.append(dict(number_index=j,original=old,permuted=new,random_replacement=pair['numbers'][j]['replacement'],permutable=possible,type=number_type(old),row=pair['numbers'][j]['row'],y=pair['numbers'][j]['y'],bbox=pair['numbers'][j]['bbox']))
  parts.append(text[last:]);permuted=''.join(parts);lines,img=render(permuted,font,root)
  # Compare line wrapping and numeric advance boxes to task06 original.
  orig_lines=text.splitlines(); normalize=lambda s:re.sub(r'\d','D',s)
  geom_ok=[normalize(x) for x in lines]==[normalize(x) for x in orig_lines] and [len(x.split()) for x in lines]==[len(x.split()) for x in orig_lines] and len(nums)==len(pair['numbers'])
  if geom_ok:
   for a,b in zip(nums,pair['numbers']):
    if a['row']!=b['row'] or a['bbox']!=b['bbox']:geom_ok=False;break
  if not geom_ok:failed.append(i)
  image=root/f'p4_permuted_{i:03d}.png';truth=root/f'p4_permuted_{i:03d}.txt';meta=root/f'p4_permuted_{i:03d}.json'
  img.save(image);truth.write_text(permuted,encoding='utf-8')
  item=dict(id=f'permuted_{i:03d}',kind='permuted',index=i,image=str(image),truth=str(truth),numbers=nums,text_tokens=len(tokenizer.encode(permuted,add_special_tokens=False)),words=len(permuted.split()),source_pair=i,geometry_ok=geom_ok)
  meta.write_text(json.dumps(item,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');manifest.append(item);metadata.append(item)
 out=OUT/'p4_pages_permuted.jsonl';out.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in manifest),encoding='utf-8')
 write(OUT/'p4_permuted_summary.json',dict(seed=SEED07,pairs=len(manifest),numbers=sum(len(x['numbers']) for x in manifest),counts=dict(counts),failed_pages=failed,unpermutable_ratio=counts['unpermutable']/sum(counts.values()),source=str(SRC/'p4_pages'),layout='DejaVu Sans 20, 1280x1280; exact line and source numeric geometry checks'))
 write(OUT/'p4_permuted_pairs.json',dict(pairs=metadata,failed_pages=failed))
 print(json.dumps(dict(pairs=len(manifest),counts=dict(counts),failed_pages=failed),ensure_ascii=False),flush=True)
if __name__=='__main__':main()
