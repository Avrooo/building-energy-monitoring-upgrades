from pathlib import Path
P=Path(__file__).parent
s=(P.parent/'phase1b/run.py').read_text();s=s[:s.index("if __name__=='__main__':")]
a=s.index('  standard=choose(rc,1,31,gap);');b=s.index(' return rows,alarms',a)
s=s[:a]+'''  for cooldown in ([15,30,60,120] if method=='peer_quantile' else [60]):
   gap=int(np.ceil(cooldown/m));daybins=1440//m
   for budget in [.1,.25,.5,1.]:
    t=max([choose(rc,.75*budget,31,gap)]+[choose(rc[i*daybins:(i+7)*daybins],np.ceil(7*budget)/7,7,gap) for i in range(25)])
    both=notify(np.r_[rc,rt],t,gap)-len(rc);bg=both[both>=0];mask=np.zeros(len(rt),bool);mask[bg]=True;daily=np.bincount(bg//daybins,minlength=61)
    for day,count in enumerate(daily):alarms.append((m,c,method,cooldown,gap*m,budget,t,day,count,len(notify(rc,t,gap))/31))
    for e,cum,bins,delta,first,oracle in prepared:
     s=e.start_min;dur=e.duration
     if s<30*1440 and s+dur>30*1440:continue
     diff=delta if e.event not in pert else delta+pt[bins]-pert[e.event];hits=replay(rt,bins,diff,t,gap,both);new=hits[(~mask[hits])&(delta[hits-bins[0]]>1e-12)];energy=e.energy
     def rem(b,lag=0):return max(0.,energy-cum[np.clip((b+1)*m-s+lag,0,dur)]) if b is not None else 0.
     def first_after(h):
      h=h[h>=first];return h[0] if len(h) else None
     b=new[0] if len(new) else None;ab=first_after(hits);bb=first_after(bg[(bg>=first)&(bg<=bins[-1])]);vals=[]
     for lag in [0,5,15,30]:
      O=rem(first,lag);A=rem(b,lag);net=rem(ab,lag)-rem(bb,lag);assert A<=O+1e-8 and net<=O+1e-8;vals.extend([O,A,net])
     rows.append((e.event,m,c,method,cooldown,budget,energy,b is not None,*vals))
''' +s[b:]
s+='''
if __name__=='__main__':
 E.to_csv(P/'events.csv',index=False)
 tasks=[('masked',m,c) for m in [5,15,30,60] for c in channels];rows=[];al=[]
 with ProcessPoolExecutor(max_workers=4) as pool:
  for j,(r,a) in enumerate(pool.map(work,tasks)):
   rows.extend(r);al.extend(a);print(j+1,len(tasks),flush=True)
 R=pd.DataFrame(rows,columns=['event','interval','channel','method','cooldown','budget','energy','detected']+[f'{x}{lag}' for lag in [0,5,15,30] for x in ['oracle','actionable','net']]);R.to_csv(P/'detail.csv.gz',index=False)
 A=pd.DataFrame(al,columns=['interval','channel','method','cooldown','actual_cooldown','budget','threshold','day','notifications','cal_rate']);A.to_csv(P/'daily_alarms.csv.gz',index=False);print('COMPLETE',len(R),len(A),flush=True)
'''
(P/'replay.py').write_text(s)
