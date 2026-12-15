"""Interannual persistence of the ERA5 compound unit series (land, aridity classes, 44 AR6 regions, 15 deserts), to
place them on the period_diff size table (size_check_period_diff.py). phi_cubic_resid = lag-1 autocorrelation of the
residual about a cubic fit to 1950-2025; phi_bc_early/late = the bias-corrected within-period values period_diff uses.
Usage: python3 unit_series_persistence.py analysis_data/audit/unit_series_persistence.csv   (2026-11-16)"""
import sys; from pathlib import Path
import numpy as np, pandas as pd, xarray as xr
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src')); sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'analysis/statistics'))
import robust_stats as RS
from chd import regions, drylands
DR=ROOT/'analysis_data'
E=np.load(DR/'cache/era5_land.npz'); cell,ai,ar6=E['cell'],E['ai'],E['ar6']
lat2=np.repeat(E['lat'],E['lon'].size)[cell]; W=np.cos(np.deg2rad(lat2))
patch=xr.open_dataset(ROOT/'figures/manuscript/nature/cache/fields.nc')['patch'].values.ravel()[cell]
pj=pd.read_json(ROOT/'figures/manuscript/nature/cache/patches.json').set_index('id')
TAB=regions.ar6_region_table(); AB=dict(zip(TAB.region_index,TAB.abbrev))
U={('aggregate','land'):np.ones(ai.size,bool)}
for i,lab in enumerate(drylands.AI_CLASS_LABELS):
    U[('aridity',lab)]=(ai>=drylands.AI_CLASS_EDGES[i])&(ai<drylands.AI_CLASS_EDGES[i+1])
for ri,ab in AB.items():
    if (ar6==ri).sum()>=50: U[('AR6',ab)]=ar6==ri
for pid,r in pj.iterrows(): U[('desert',r['name'])]=patch==pid
c=np.load(DR/'swap/era5_1950_2025_cells.npz'); yrs=c['years']; A=c['compound'].astype(float)
rows=[]
t=np.arange(76.)
for (k,n),m in U.items():
    w=W*m; y=A@w/w.sum()
    res=y-np.polyval(np.polyfit(t,y,3),t)
    phi_noise=RS.acf(res,1)[1]
    pd_=RS.period_diff(y,yrs,(1950,1979),(1996,2025))
    rows.append(dict(kind=k,unit=n,phi_cubic_resid=phi_noise,phi_bc_early=pd_['early_phi_bc'],phi_bc_late=pd_['late_phi_bc'],p=pd_['p_diff'],chg=pd_['diff']))
d=pd.DataFrame(rows)
pd.set_option('display.width',200)
print(d.groupby('kind')[['phi_cubic_resid','phi_bc_early','phi_bc_late']].describe(percentiles=[.5,.9]).round(2).T)
d.to_csv(sys.argv[1],index=False)
print(d[(d.p>0.001)&(d.p<0.2)].round(3).to_string())
