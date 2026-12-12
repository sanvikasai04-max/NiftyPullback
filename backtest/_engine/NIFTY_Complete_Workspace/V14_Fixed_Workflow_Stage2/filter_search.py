import sys,itertools,json,numpy as np,pandas as pd
from pathlib import Path
OUT=Path(__file__).parent; D=OUT.parent
sys.path[:0]=[str(D/'V14_Fixed_Workflow_Restoration'),str(D/'V14_Restoration_Audit')]
import fixed_workflow as fw
from restore_overlays import groups
E=1e-7; KEY=['date','signal_time','side']
def features(r):
 o,h,l,c,t,ix=groups[r.date];i=ix[r.signal_time];j=ix[r.reference];s=1 if r.side in ('BUY','CE') else -1
 b=abs(c[i]-o[i]);rg=max(h[i]-l[i],E);rb=abs(c[j]-o[j]);rr=max(h[j]-l[j],E);lv=h[j] if s==1 else l[j];w=h[i]-max(o[i],c[i]) if s==1 else min(o[i],c[i])-l[i];ow=min(o[i],c[i])-l[i] if s==1 else h[i]-max(o[i],c[i]);z=dict(p=r.pullback,risk=abs(r.entry-r.sl),body=b,rb=rb,ref_strength=rb/rr,dist=s*(c[i]-lv),wick=w,ow=ow/rg,zone=bool(any(fw.zones(o,h,l,c,i,s,j))))
 for name,k in [('ref',j),('prev',i-1)]:
  x=max(0,min(h[i],h[k])-max(l[i],l[k]));r2=h[k]-l[k]
  for tag,den in [('conf',rg),('other',r2),('min',min(rg,r2)),('max',max(rg,r2))]:z[f'overlap_{name}_{tag}']=x/max(den,E)
 for n in (3,4,5,6,8,10,12,15,20):
  a=max(0,i-n);q=slice(a,i);u=slice(a,i+1);rgs=h[q]-l[q];avg=max(np.mean(rgs),E);prev=np.r_[o[a],c[a:i-1]];tr=np.maximum(rgs,np.maximum(abs(h[q]-prev),abs(l[q]-prev)));z[f'bodyatr_range_{n}']=b/avg;z[f'bodyatr_tr_{n}']=b/max(np.mean(tr),E)
  ext=h[q] if s==1 else l[q];edge=max(ext) if s==1 else min(ext)
  for tag,v in [('close',c[i]),('extreme',h[i] if s==1 else l[i]),('open',o[i])]:z[f'room_{tag}_{n}']=s*(edge-v)
  z[f'net_inc_{n}']=s*(c[i]-c[a]);z[f'net_prev_{n}']=s*(c[i-1]-c[max(0,a-1)]);z[f'net_open_{n}']=s*(c[i]-o[a]);z[f'opp_close_inc_{n}']=sum(s*np.diff(c[u])<-E);z[f'opp_close_prev_{n}']=sum(s*np.diff(c[max(0,a-1):i])<-E)
  for tag,ss in [('inc',u),('prev',q)]:
   z[f'opp_body_{tag}_{n}']=sum(s*(c[ss]-o[ss])<-E);z[f'press_{tag}_{n}']=sum(np.maximum(0,-s*(c[ss]-o[ss])))/avg;z[f'stretch_{tag}_{n}']=s*(c[i]-np.mean(c[ss]));hh=h[ss];ll=l[ss];rs=np.maximum(hh-ll,E);inter=np.maximum(0,np.minimum(hh[1:],hh[:-1])-np.maximum(ll[1:],ll[:-1]));
   for k,den in [('cur',rs[1:]),('prev',rs[:-1]),('min',np.minimum(rs[1:],rs[:-1])),('max',np.maximum(rs[1:],rs[:-1]))]:z[f'overlap_{tag}_{n}_{k}']=np.mean(inter/den) if len(inter) else 0
  for tag,v in [('ref',lv),('recent',edge),('conf',h[i] if s==1 else l[i])]:
   for tol in (0,1,2,3,5,8,10):z[f'retest_{tag}_{n}_{tol}']=sum(abs(ext-v)<=tol+E);z[f'failed_{tag}_{n}_{tol}']=sum((s*(ext-v)>=-tol-E)&(s*(c[q]-v)<=E))
 for m in (3,4,5,6,8,10,12,15,20):
  a=max(0,i-m);ar=max(np.mean(h[a:i]-l[a:i]),E);ab=max(np.mean(abs(c[a:i]-o[a:i])),E)
  for n in (3,4,5,6,8,10):
   q=max(0,i-n);opp=sum(np.maximum(0,-s*(c[q:i]-o[q:i])));z[f'press_range_{n}_{m}']=opp/ar;z[f'press_body_{n}_{m}']=opp/ab
 for n in (1,5,10,15,30,60):z[f'open_{n}']=s*(c[i]-(max(h[:min(n,i)]) if s==1 else min(l[:min(n,i)])))
 return z

def specs(F):
 S={};P=lambda p:[('p','==',p)] if p else []
 def add(k,*args):S.setdefault(k,[]).append(args)
 def cross(k,base,options):
  for x in itertools.product(*options):add(k,*base,*x)
 def cols(pre,op,val):return [(c,op,val) for c in F.columns if c.startswith(pre)]
 cross(5,P(1)+[('risk','<=',15)],[cols('overlap_','>=',.85)])
 cross(6,P(2)+[('risk','<=',15)],[cols('bodyatr_','<=',.75)])
 cross(7,P(2),[cols('room_','<=',5),cols('opp_','>=',3)])
 cross(8,P(3)+[('body','<=',10)],[cols('opp_','>=',3)])
 cross(9,[],[cols('room_','<=',5),cols('net_','<=',0)])
 for p in (0,1,2,3):add(10,*P(p),('wick','>',2),('risk','<=',10))
 cross(11,[('body','<=',10)],[cols('opp_','>=',4)])
 add(12,*P(1),('body','<=','rb'),('risk','<=',15));cross(13,[('dist','<=',1)],[cols('room_','<=',10)]);add(14,('ow','>=',.3),('zone','==',0))
 n3=lambda op,v:[(x,op,v) for x in ['net_inc_3','net_prev_3','net_open_3']]
 cross(15,[],[n3('<=',2),cols('room_','<=',5)]);cross(16,[('wick','>',2)],[n3('<=',0)])
 cross(17,P(2)+[('ref_strength','<=',.5)],[cols('bodyatr_','<=',1)]);cross(18,P(2),[cols('open_','<=',0),cols('retest_','>=',3)]);add(19,('ref_strength','<=',.25),('dist','<=',3));cross(20,P(1),[cols('press_','>=',2),cols('room_','<=',5)]);cross(21,[],[cols('press_','>=',2),cols('opp_','>=',4)]);cross(22,[],[cols('failed_','>=',3),cols('stretch_','<=',0)]);cross(23,[('ref_strength','<=',.25)],[cols('opp_','>=',4)])
 return S

def mask(f,spec):
 m=np.ones(len(f),bool)
 for key,op,v in spec:
  a=f[key].to_numpy();b=f[v].to_numpy() if isinstance(v,str) else v
  m&={'<=':lambda:a<=b+E,'>=':lambda:a>=b-E,'>':lambda:a>b+E,'==':lambda:a==b}[op]()
 return m
if __name__=='__main__':
 ref=pd.read_csv(D/'V5_FVG_OB_pullback_audit.csv');F=pd.DataFrame([features(r) for r in ref.itertuples()]);S=specs(F);old=pd.read_csv(D/'V14_Fixed_Workflow_Restoration/entry_feature_audit.csv');keep=~old.rules.fillna('').map(lambda z:any(int(k[1:])<=4 for k in z.split(';') if k)).values
 rows=[];selected={};wins=ref.net.values>0
 for stage,lo,hi,filename in [('V7',5,11,'V6_deep_candidate_trades.csv'),('V8',12,16,'V8_trades.csv'),('V9',17,23,'V9_trades.csv')]:
  exp=ref[KEY].merge(pd.read_csv(D/filename)[KEY],how='left',indicator=True)._merge.eq('both').values;beam=[(keep.copy(),[])]
  def rank(z):
   a=z[0];fp=~a&exp;fn=a&~exp;return ((fp&wins).sum(),fp.sum()*3+fn.sum(),fp.sum(),fn.sum())
  for k in range(lo,hi+1):
   unique={}
   for spec in S[k]:
    m=mask(F,spec)&keep;unique.setdefault(np.packbits(m).tobytes(),(spec,m))
   nxt={}
   for km,sel in beam:
    for spec,m in unique.values():
     nm=km&~m;nxt.setdefault(np.packbits(nm).tobytes(),(nm,sel+[(k,spec)]))
   beam=sorted(nxt.values(),key=rank)[:100]
  keep,sel=beam[0];selected.update(sel);rows.append(dict(stage=stage,expected_keep=int(exp.sum()),candidate_keep=int(keep.sum()),exact=int((keep==exp).sum()),false=int((~keep&exp).sum()),missed=int((keep&~exp).sum()),winners_removed=int((~keep&wins).sum())));x=ref[KEY+['net']].copy();x['expected_keep']=exp;x['candidate_keep']=keep;x.to_csv(OUT/f'{stage}_audit.csv',index=False);print(rows[-1],flush=True)
 pd.DataFrame(rows).to_csv(OUT/'filter_parity.csv',index=False);(OUT/'selected_rules.json').write_text(json.dumps(selected,indent=2));print(json.dumps(selected),flush=True)
