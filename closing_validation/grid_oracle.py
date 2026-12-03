import pandas as pd,numpy as np
from pathlib import Path
P=Path(__file__).parent;o=pd.read_csv(P/'oracle_check.csv');o['grid_theory']=o.apply(lambda r:100*np.maximum(r.duration-np.arange(5 if r.study=='E29' else 1,r.interval+1,5 if r.study=='E29' else 1),0).mean()/r.duration,axis=1);o['grid_error_pp']=o.observed-o.grid_theory;o.to_csv(P/'oracle_grid_check.csv',index=False)
