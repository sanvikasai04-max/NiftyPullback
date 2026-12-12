import numpy as np

def features(row,bars):
    (o,h,l,c),ix=bars[row.date];i=ix[row.signal_time];s=1 if row.side=='CE' else -1
    assert ix[row.entry_time]==i+1
    if i<10:return {}
    O=s*o[:i+1];C=s*c[:i+1];H=(h if s==1 else -l)[:i+1];L=(l if s==1 else -h)[:i+1]
    A=np.mean(H[-11:-1]-L[-11:-1]);e=1e-9;z={}
    if A<=e:return z
    for n in (5,10,20):
        for w in (5,10,20):
            if i<n+w-1:continue
            fails=[];opp=[];br=0
            for k in range(i-w+1,i+1):
                hi=H[k-n:k].max();lo=L[k-n:k].min()
                if H[k]>hi and C[k]<=hi and C[k:].max()<=hi:fails.append((k,hi))
                if L[k]<lo and C[k]>=lo and C[k:].min()>=lo:opp.append(k)
                if C[k]>hi:br+=1
            p=f'fb{n}_{w}';z.update({p+'_count':len(fails),p+'_opp_count':len(opp),p+'_breaks':br})
            if fails:
                k,level=fails[-1];z[p+'_age']=i-k;z[p+'_dist']=(level-C[i])/A
    for n in (5,10,15,20,30):
        if i<2*n:continue
        hh=H[i-n:i];ll=L[i-n:i];cc=C[i-n:i];oo=O[i-n:i];width=hh.max()-ll.min();prev=H[i-2*n:i-n].max()-L[i-2*n:i-n].min();inter=np.maximum(0,np.minimum(hh[1:],hh[:-1])-np.maximum(ll[1:],ll[:-1]));p=f'box{n}'
        z.update({p+'_width':width/A,p+'_compression':width/max(prev,e),p+'_overlap':np.mean(inter/np.maximum(np.minimum(hh[1:]-ll[1:],hh[:-1]-ll[:-1]),e)),p+'_eff':abs(cc[-1]-oo[0])/max(np.abs(np.diff(np.r_[oo[0],cc])).sum(),e),p+'_pos':(C[i]-ll.min())/max(width,e),p+'_room':(hh.max()-C[i])/A,p+'_adverse':np.mean(cc<oo)})
    for t in (5,15,30):
        count=(i+1)//t
        if count<2:continue
        end=count*t;ho=O[:end].reshape(count,t)[:,0];hc=C[:end].reshape(count,t)[:,-1];hh=H[:end].reshape(count,t).max(1);hl=L[:end].reshape(count,t).min(1);r=hh-hl;p=f'h{t}'
        z.update({p+'_last_body':(hc[-1]-ho[-1])/max(r[-1],e),p+'_last_closepos':(hc[-1]-hl[-1])/max(r[-1],e),p+'_current_pos':(C[i]-hl[-1])/max(r[-1],e),p+'_room':(hh[-1]-C[i])/A,p+'_lower_high':float(hh[-1]<hh[-2]),p+'_lower_low':float(hl[-1]<hl[-2]),p+'_inside':float(hh[-1]<=hh[-2] and hl[-1]>=hl[-2]),p+'_failed_break':float(hh[-1]>hh[-2] and hc[-1]<=hh[-2])})
        for n in (2,3,4,6):
            if count<n:continue
            a=ho[-n:];b=hc[-n:];u=hh[-n:];v=hl[-n:];rg=u-v;width=u.max()-v.min();d=np.diff(np.r_[a[0],b]);inter=np.maximum(0,np.minimum(u[1:],u[:-1])-np.maximum(v[1:],v[:-1]));q=f'{p}_{n}'
            z.update({q+'_progress':(b[-1]-a[0])/max(rg.mean(),e),q+'_eff':(b[-1]-a[0])/max(np.abs(d).sum(),e),q+'_width':width/max(rg.mean(),e),q+'_overlap':np.mean(inter/np.maximum(np.minimum(rg[1:],rg[:-1]),e)),q+'_adverse':np.mean(b<a),q+'_lower_highs':np.mean(np.diff(u)<0),q+'_lower_lows':np.mean(np.diff(v)<0),q+'_pos':(C[i]-v.min())/max(width,e),q+'_room':(u.max()-C[i])/A})
    return z

def matched_rules(z,rules):
    return [r['name'] for r in rules if all(np.isfinite(z.get(k,np.nan)) and (z[k]>=v if op=='>=' else z[k]<=v) for k,op,v in r['conditions'])]
