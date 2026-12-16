"""Freeze new paired pages and geometry without looking at OCR outputs."""
from p4_common import *
import random,collections
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import matplotlib
import pyarrow.parquet as pq
from transformers import AutoTokenizer

def clean(s):
 if re.match(r'^\s*=.*=\s*$',s) or not s.strip():return None
 s=s.replace(' @-@ ','-').replace(' @,@ ', ',').replace(' @.@ ','.')
 s=re.sub(r'\s+([,.;:!?%\)\]])',r'\1',s)
 s=re.sub(r'([\(\[])\s+',r'\1',s)
 return norm(s)

def number_type(s):
 if re.fullmatch(r'\d{4}',s) and 1000<=int(s)<=2099:return 'year_style'
 n=sum(c.isdigit() for c in s)
 return '1-3_digits' if n<=3 else '4_digits_other' if n==4 else '5+_digits'

def substitute(s,rng):
 # First digit, rather than first character: minus signs do not remove the rule.
 first=next(i for i,c in enumerate(s) if c.isdigit())
 while True:
  new=''.join(str(rng.randrange(1,10) if i==first and c!='0' else rng.randrange(10)) if c.isdigit() else c for i,c in enumerate(s))
  if new!=s:return new

def wrap(text,font):
 words=text.split();lines=[];bounds=[];start=0;line=''
 for i,word in enumerate(words):
  trial=(line+' '+word).strip()
  if font.getlength(trial)>1152 and line:
   lines.append(line);bounds.append([start,i]);start=i;line=word
  else:line=trial
 if line:lines.append(line);bounds.append([start,len(words)])
 return lines,bounds

def layout(text,font,size):
 lines,bounds=wrap(text,font);draw=ImageDraw.Draw(Image.new('RGB',(1280,1280)))
 digits=[]
 for j,line in enumerate(lines):
  yc=64+(j+.5)*(size+7)
  for m in NUMBER.finditer(line):
   x=64+font.getlength(line[:m.start()]);y=yc/1280
   # Layout rectangle uses advances; ink extents vary across digit shapes.
   advance=font.getlength(m.group());line_box=[x,yc-(size+7)/2,x+advance,yc+(size+7)/2]
   ink=list(draw.textbbox((x,yc),m.group(),font=font,anchor='lm'))
   digits.append(dict(text=m.group(),row=j,y=y,bbox=line_box,ink_bbox=ink,local_span=list(m.span())))
 return lines,bounds,digits

def dist(values):
 return dict(n=len(values),min=int(min(values)),q25=float(np.percentile(values,25)),median=float(np.median(values)),q75=float(np.percentile(values,75)),max=int(max(values)),mean=float(np.mean(values)))
