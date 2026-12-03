from pathlib import Path
import numpy as np,pandas as pd
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
P=Path(__file__).parent;D=[0,5,15,30,60];durations=[5,15,30,60,180,360,720,1440]
audit_files=sorted(P.glob('*_audit.csv')); audit_files=[p for p in audit_files if p.name!='reconstruction_audit.csv']
A=pd.concat([pd.read_csv(p) for p in audit_files],ignore_index=True) if audit_files else pd.read_csv(P/'reconstruction_audit.csv');assert len(A)==107;A.to_csv(P/'reconstruction_audit.csv',index=False);print(A[['arm_rows','events','positive_opportunity_rows']].sum());print(A[['max_zero_delay_error','max_oracle_error']].max())
parts=sorted(P.glob('*_delay.csv.gz'))
E=pd.concat([pd.read_csv(p,dtype={'unit':str}) for p in parts],ignore_index=True) if parts else pd.read_csv(P/'event_delay_results.csv.gz',dtype={'unit':str});assert len(E)==211968
E.to_csv(P/'event_delay_results.csv.gz',index=False)
E['study']=np.where(E.family=='EnerNOC','E29',np.where(E.unit=='1','E27','E28'));E['arm']=np.where(E.interval==60,np.where(np.where(E.study=='E29',E.method=='calendar_mean',E.method=='calendar_quantile'),'B','D'),np.where(np.where(E.study=='E29',E.method=='calendar_mean',E.method=='calendar_quantile'),'M','MD'))
ix=['study','unit','channel','event','day','duration'];X=E.pivot(index=ix,columns='arm',values=['energy']+[f'R{d}' for d in D]);assert not X.isna().any().any();Z=X['energy'][['B']].rename(columns={'B':'energy'}).copy()
for l in D:
 for a in ['B','M','D','MD']:Z[f'{a}{l}']=X[f'R{l}'][a]
 Z[f'diff{l}']=Z[f'M{l}']-Z[f'D{l}']
Z=Z.reset_index();assert len(Z)==52992
rng=np.random.default_rng(20261208);N=3000;out=[];units=[]
for study,G in Z.groupby('study'):
 for label,S in [(str(t),G[G.duration==t]) for t in durations]+[('short',G[G.duration<=60]),('long',G[G.duration>=180])]:
  for l in D:
   cols=['energy']+[f'{a}{l}' for a in ['B','M','D','MD']]+[f'diff{l}'];U=S.groupby('unit')[cols].sum();V=U.iloc[:,1:].div(U.energy,axis=0)*100
   means=V.mean();c=means.iloc[-1];lo=hi=loo_min=loo_max=np.nan
   if study=='E27':
    day=S.groupby('day')[[f'diff{l}','energy']].sum().reindex(range(306),fill_value=0).to_numpy();idx=(rng.integers(0,306,size=(N,44,1))+np.arange(7))%306;b=day[idx.reshape(N,-1)[:,:306]].sum(1);lo,hi=np.quantile(100*b[:,0]/b[:,1],[.025,.975])
   elif study=='E29':
    v=V.iloc[:,-1].to_numpy();b=rng.choice(v,size=(N,len(v)),replace=True).mean(1);lo,hi=np.quantile(b,[.025,.975])
   else:
    v=V.iloc[:,-1].to_numpy();loo=(v.sum()-v)/(len(v)-1);loo_min,loo_max=loo.min(),loo.max()
   out.append(dict(study=study,duration=label,delay=l,events=len(S),units=len(V),baseline=means.iloc[0],meter=means.iloc[1],detector=means.iloc[2],both=means.iloc[3],contrast=c,lo=lo,hi=hi,loo_min=loo_min,loo_max=loo_max,positive_units=int((V.iloc[:,-1]>1e-10).sum())))
   for u,row in V.iterrows():units.append(dict(study=study,duration=label,delay=l,unit=u,baseline=row.iloc[0],meter=row.iloc[1],detector=row.iloc[2],both=row.iloc[3],contrast=row.iloc[4]))
R=pd.DataFrame(out);R.to_csv(P/'delay_summary.csv',index=False);pd.DataFrame(units).to_csv(P/'unit_delay_summary.csv',index=False)
ref=pd.read_csv(P.parent/'closing_validation/timescale.csv');a=R[(R.delay==0)&~R.duration.isin(['short','long'])].copy();a.duration=a.duration.astype(int);a=a.merge(ref,on=['study','duration']);assert len(a)==24;assert np.allclose(a.contrast,a.gross,atol=1e-9);print('zero delay max contrast error',abs(a.contrast-a.gross).max());print(R[R.duration.isin(['short','long'])][['study','duration','delay','meter','detector','contrast','lo','hi','loo_min','loo_max','positive_units']].round(3).to_string(index=False));print(R[R.duration=='60'][['study','delay','meter','detector','contrast']].round(3).to_string(index=False))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8})
fig,axs=plt.subplots(3,1,figsize=(8,6.6),layout='constrained');norm=TwoSlopeNorm(vmin=-18,vcenter=0,vmax=18)
for ax,study,title in zip(axs,['E27','E28','E29'],['(a) CU-BEMS Floor 1, Mar–Dec 2019','(b) CU-BEMS Floors 2–7','(c) EnerNOC, 100 sites']):
 a=R[(R.study==study)&~R.duration.isin(['short','long'])].pivot(index='delay',columns='duration',values='contrast').reindex(index=D,columns=list(map(str,durations))).to_numpy();im=ax.imshow(a,cmap='RdBu_r',norm=norm,aspect='auto');ax.set_title(title,loc='left',fontweight='bold');ax.set_xticks(range(8),[str(v) for v in durations]);ax.set_yticks(range(5),D);ax.set_ylabel('Response delay (min)');ax.tick_params(length=0);ax.set_xticks(np.arange(-.5,8,1),minor=True);ax.set_yticks(np.arange(-.5,5,1),minor=True);ax.grid(which='minor',color='white',lw=.75);ax.tick_params(which='minor',length=0)
 for i in range(5):
  for j in range(8):ax.text(j,i,f'{a[i,j]:.1f}' if abs(a[i,j])>=.05 else '0.0',ha='center',va='center',fontsize=8,color='white' if abs(a[i,j])>10 else '#151515')
axs[-1].set_xlabel('Disturbance duration (min)');cb=fig.colorbar(im,ax=axs,shrink=.9,pad=.02);cb.set_label('Meter minus detector opportunity (pp)');fig.savefig(P/'Fig13.png',dpi=350,bbox_inches='tight');fig.savefig(P/'Fig13.pdf',bbox_inches='tight')
