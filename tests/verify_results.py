"""Verify archived numerical evidence without the original measurement archives."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
F = ROOT / 'final_validation'
D = ROOT / 'e35'
C = ROOT / 'closing_validation'
DELAYS = [0, 5, 15, 30, 60]

def close(a,b):
    np.testing.assert_allclose(a,b,rtol=1e-9,atol=1e-8)

# Confirm the frozen protocol files remain unchanged.
for p in ROOT.rglob('protocol.sha256'):
    for line in p.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest, p
print('PASS: protocol digests')
# Reconstruct the primary four-arm results from the actual E27–E29 records.
parts = sorted((F/'parts').glob('*_events.csv.gz'))
assert len(parts) == 107
E = pd.concat([pd.read_csv(p,dtype={'unit':str}) for p in parts],ignore_index=True)
assert len(E)==318474
E = E[(E.group=='original') & (E.method!='fusion')].copy()
E['study']=np.where(E.family=='EnerNOC','E29',np.where(E.unit=='1','E27','E28'))
E['arm']=np.where(E.interval==60,np.where(np.where(E.study=='E29',E.method=='calendar_mean',E.method=='calendar_quantile'),'B','D'),np.where(np.where(E.study=='E29',E.method=='calendar_mean',E.method=='calendar_quantile'),'M','MD'))
key=['study','unit','channel','event','duration','day']
Z=E.pivot(index=key,columns='arm',values=['energy','actionable','net','oracle'])
assert len(Z)==52992 and not Z.isna().any().any()
for arm in ['M','D','MD']:close(Z.energy.B,Z.energy[arm])
assert (Z.actionable>=-1e-8).all().all() and (Z.actionable<=Z.oracle+1e-8).all().all()
X=pd.DataFrame({'energy':Z.energy.B,'gross':Z.actionable.M-Z.actionable.D,'net':Z.net.M-Z.net.D}).reset_index()
X['regime']=np.where(X.duration<=60,'short','long')
stats=pd.read_csv(C/'final_statistics.csv').set_index(['study','regime'])
for (study,regime), group in X.groupby(['study','regime']):
    by=group.groupby('unit')[['energy','gross','net']].sum()
    result=by[['gross','net']].div(by.energy,axis=0)*100
    close(result.mean().to_numpy(),stats.loc[(study,regime),['gross','net']].astype(float).to_numpy())
    if study=='E29' and regime=='short':assert (result.gross>0).sum()==97
print('PASS: 52,992 paired scenarios, gross/signed contrasts and 97/100 site result')
a=pd.read_csv(F/'alarm_audit.csv');assert len(a)==7328 and (a.notifications<=a.cap).all()
print('PASS: 7,328 unit-month policies comply with their quota')
Q=pd.read_csv(D/'event_delay_results.csv.gz',dtype={'unit':str});assert len(Q)==211968
assert (Q[[f'R{d}' for d in DELAYS]]>=-1e-8).all().all()
assert (np.diff(Q[[f'R{d}' for d in DELAYS]].to_numpy(),axis=1)<=1e-8).all()
close(Q.R0,Q.actionable)
for d in DELAYS:assert (Q.loc[Q.duration<=d,f'R{d}'].abs()<=1e-8).all()
assert (Q.R0<=Q.oracle+1e-8).all()
keys=['family','unit','channel','event','interval','method','duration','day']
assert not Q.duplicated(keys).any()
T=Q.merge(E[keys+['energy','actionable']],on=keys,validate='one_to_one',suffixes=('_delay','_original'))
assert len(T)==len(Q);close(T.energy_delay,T.energy_original);close(T.R0,T.actionable_original)
Q['study']=np.where(Q.family=='EnerNOC','E29',np.where(Q.unit=='1','E27','E28'))
Q['arm']=np.where(Q.interval==60,np.where(np.where(Q.study=='E29',Q.method=='calendar_mean',Q.method=='calendar_quantile'),'B','D'),np.where(np.where(Q.study=='E29',Q.method=='calendar_mean',Q.method=='calendar_quantile'),'M','MD'))
s=pd.read_csv(D/'delay_summary.csv',dtype={'duration':str}).set_index(['study','duration','delay'])
assert len(s)==150
for study,g in Q.groupby('study'):
    for label,h in [(str(t),g[g.duration==t]) for t in [5,15,30,60,180,360,720,1440]] + [('short',g[g.duration<=60]),('long',g[g.duration>=180])]:
        by=h.groupby(['unit','arm'])[['energy']+[f'R{d}' for d in DELAYS]].sum()
        v=by.drop(columns='energy').div(by.energy,axis=0).unstack('arm')*100
        for d in DELAYS:
            means=v[f'R{d}'].mean(); row=s.loc[(study,label,d)]
            close([means.B,means.M,means.D,means.MD,means.M-means.D],row[['baseline','meter','detector','both','contrast']].astype(float).to_numpy())
            assert row.positive_units==((v[f'R{d}'].M-v[f'R{d}'].D)>1e-10).sum()
print('PASS: all 1,059,840 delayed outcomes, 150 summary cells, original zero-delay agreement and monotonicity')
print('Archived evidence checks completed. No raw-data model retraining was performed.')
