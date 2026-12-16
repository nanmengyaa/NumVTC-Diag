"""Page-cluster bootstrap; fixed Base/Small comparison and stopping rule."""
from p4_common import *
import numpy as np
import csv

def ci(a):
 z=np.asarray(a);v=z[np.isfinite(z)]
 return dict(low=float(np.percentile(v,2.5)) if len(v) else None,high=float(np.percentile(v,97.5)) if len(v) else None,finite_fraction=float(len(v)/len(z)))
def record(a):return dict(value=float(a[0]) if np.isfinite(a[0]) else None,ci=ci(a[1:]))
def ratio(w,a,b):
 num=w@np.asarray(a);den=w@np.asarray(b)
 return np.divide(num,den,out=np.full(len(w),np.nan),where=den>0)
def ranking(rows,w,field):
 scores=[];labels=[];pages=[]
 for p,r in enumerate(rows):
  for d in r['numbers']:
   if d['status']=='deletion':continue
   scores.append(1-d['min_probability'] if field=='min' else -d['mean_log_probability']);labels.append(d['status']!='correct');pages.append(p)
 if not scores:return np.full(len(w),np.nan),np.full(len(w),np.nan)
 scores=np.asarray(scores);labels=np.asarray(labels);pages=np.asarray(pages);values,groups=np.unique(scores,return_inverse=True)
 positive=np.zeros((len(rows),len(values)));negative=np.zeros_like(positive)
 np.add.at(positive,(pages[labels],groups[labels]),1)
 np.add.at(negative,(pages[~labels],groups[~labels]),1)
 auc=[];ap=[]
 for j in range(0,len(w),100):
  p=w[j:j+100]@positive;n=w[j:j+100]@negative;P=p.sum(1);N=n.sum(1)
  cn=n.cumsum(1);a=(p*(cn-.5*n)).sum(1)
  a=np.divide(a,P*N,out=np.full(len(P),np.nan),where=(P*N)>0)
  pp=p[:,::-1];nn=n[:,::-1];cp=pp.cumsum(1);total=(pp+nn).cumsum(1)
  precision=np.divide(cp,total,out=np.zeros_like(cp),where=total>0)
  av=np.divide((pp*precision).sum(1),P,out=np.full(len(P),np.nan),where=P>0)
  # AUPRC with no correct examples is not a useful error detector either.
  av[N==0]=np.nan
  auc.extend(a);ap.extend(av)
 return np.array(auc),np.array(ap)

def summaries(rows,w):
 data={};n=[r['n_truth_numbers'] for r in rows]
 def counts(status):return [sum(d['status']==status for d in r['numbers']) for r in rows]
 data['CER']=ratio(w,[r['cer_edits'] for r in rows],[r['n_truth_chars'] for r in rows]);data['WER']=ratio(w,[r['wer_edits'] for r in rows],[r['n_truth_words'] for r in rows])
 for status in ['correct','format_substitution','other_substitution','deletion']:data[status]=ratio(w,counts(status),n)
 errors=[sum(d['status']!='correct' for d in r['numbers']) for r in rows]
 data['numeric_error_rate']=ratio(w,errors,n)
 subs=[sum(d['status'] in ['format_substitution','other_substitution'] for d in r['numbers']) for r in rows]
 high=[sum(d['status'] in ['format_substitution','other_substitution'] and d['min_probability']>.9 for d in r['numbers']) for r in rows]
 data['confident_wrong']=ratio(w,high,subs)
 data['format_share_of_substitutions']=ratio(w,counts('format_substitution'),subs)
 whole=[sum(d.get('deletion_kind')=='whole_row' for d in r['numbers']) for r in rows]
 data['whole_row_share_of_deletions']=ratio(w,whole,counts('deletion'))
 data['output_coverage']=ratio(w,[r['n_truth_numbers']-sum(d['status']=='deletion' for d in r['numbers']) for r in rows],n)
 for tag,a,b in [('top',0,1/3),('middle',1/3,2/3),('bottom',2/3,1.01)]:
  eligible=[[d for d in r['numbers'] if a<=d['y']<b] for r in rows]
  data[tag+'_error_rate']=ratio(w,[sum(d['status']!='correct' for d in dd) for dd in eligible],[len(dd) for dd in eligible])
 for score in ['min','meanlog']:
  data['AUROC_'+score],data['AUPRC_'+score]=ranking(rows,w,score)
 return data,dict(pages=len(rows),n_truth_numbers=sum(n),n_numeric_errors=sum(errors),n_aligned_output_errors=sum(subs),n_deleted=sum(counts('deletion')),n_inserted=sum(r['n_inserted_numbers'] for r in rows),runaway_pages=sum(r['runaway'] for r in rows),truncated_pages=sum(r['truncated'] for r in rows),whole_rows_deleted=sum(r['n_whole_rows_deleted'] for r in rows),whole_cells_deleted=sum(r['n_whole_cells_deleted'] or 0 for r in rows),seconds_mean=float(np.mean([r['seconds'] for r in rows])))
