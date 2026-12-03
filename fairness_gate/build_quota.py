from pathlib import Path
P=Path(__file__).parent
s=(P.parent/'phase2/replay.py').read_text()
s=s.replace('P=Path(__file__).parent',"P=Path(__file__).parent\nTH=pd.read_csv(P.parent/'phase2/daily_alarms.csv.gz').query('cooldown==60').drop_duplicates(['interval','channel','method','budget']).set_index(['interval','channel','method','budget']).threshold")
s=s.replace("for method in ['median','calendar_mean','calendar_quantile','peer_mean','peer_quantile']:","for method in ['calendar_mean','calendar_quantile','peer_quantile']:")
s=s.replace("for cooldown in ([15,30,60,120] if method=='peer_quantile' else [60]):","for cooldown in [60]:")
a=s.index('    t=max(');b=s.index('    for day,count',a)
s=s[:a]+'''    t=TH.loc[(m,c,method,budget)];prev=notify(rc,t,gap)-len(rc);last=prev[-1] if len(prev) else -1000000
    bg=[];count=0;mo=0;monthstart=30*daybins
    for j in np.flatnonzero(rt>t):
     mm=int(j>=monthstart)
     if mm!=mo:count=0;mo=mm
     day=(j-mm*monthstart)//daybins+1
     if j-last>=gap and count<int(np.floor(budget*day+1e-9)):
      bg.append(j);last=j;count+=1
    bg=np.array(bg,dtype=int);both=np.r_[prev,bg];mask=np.zeros(len(rt),bool);mask[bg]=True;daily=np.bincount(bg//daybins,minlength=61)
    assert daily[:30].sum()<=np.floor(30*budget+1e-9) and daily[30:].sum()<=np.floor(31*budget+1e-9)
''' +s[b:]
a=s.index('     diff=delta');b=s.index('     def rem',a)
s=s[:a]+'''     diff=delta if e.event not in pert else delta+pt[bins]-pert[e.event];k=np.searchsorted(both,bins[0]);last=both[k-1] if k else -1000000;mo=int(bins[0]>=monthstart);count=np.searchsorted(bg,bins[0])-np.searchsorted(bg,mo*monthstart);hits=[]
     for j in np.flatnonzero(rt[bins]+diff>t):
      bb=bins[j];day=(bb-mo*monthstart)//daybins+1
      if bb-last>=gap and count<int(np.floor(budget*day+1e-9)):
       hits.append(bb);last=bb;count+=1
     hits=np.array(hits,dtype=int);new=hits[(~mask[hits])&(delta[hits-bins[0]]>1e-12)];energy=e.energy
''' +s[b:]
s=s.replace("P/'events.csv'","P/'quota_events.csv'").replace("P/'detail.csv.gz'","P/'quota_detail.csv.gz'").replace("P/'daily_alarms.csv.gz'","P/'quota_daily_alarms.csv.gz'")
(P/'quota_replay.py').write_text(s)
