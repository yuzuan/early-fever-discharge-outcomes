from common import *
m=load('02_models.py')
a,d=get_main();d=m.prep(d);d['functional_outcome']=d.functional_outcome.astype(int)
kn=m.U.rcs_knots(d.age)
old=pd.read_parquet(P/'cache/posthoc_imputed_m20.parquet')
cc=d.dropna(subset=m.IMP).reset_index(drop=True)
assert len(cc)==1810
ims=m.impute(d,'functional_outcome')
diff=[]
for i,z in enumerate(ims,1):
 w=old[old._imp==i]
 assert np.array_equal(w.hadm_id,z.hadm_id)
 diff.append(np.abs(w[m.IMP].to_numpy()-z[m.IMP].to_numpy()).max())
print('knots',kn,'regen max abs',max(diff),flush=True)
assert max(diff)<1e-6
fields=['fever','functional_outcome','age','log_n_temp','in_hospital_mortality','discharge_home',*m.IMP,*m.U.CATEGORY_LEVELS]
def export(zs,key,start):
 tab=pd.concat([z[fields].assign(mi=i) for i,z in enumerate(zs,start)],ignore_index=True)
 tab.to_csv(C/(key+'.csv'),index=False)
export([cc]+ims,'same',0)
checks=[]
for i,z in enumerate([cc]+ims):
 x=m.design(z,kn,['fever'])
 fit=m.U.fit_ordered(z,'functional_outcome',x)
 checks.append(dict(mi=i,n=len(z),beta=fit['params'][0],se=np.sqrt(fit['cov'][0,0]),loglik=fit['llf'],p_terms=len(x.columns),regen_max_diff=0 if not i else diff[i-1]))
 save(checks,'python_ordinal')
print('primary',m.U.rubin_pool([w['beta'] for w in checks[1:]],[w['se']**2 for w in checks[1:]]),flush=True)
z=d[~(d.discharge_location.isna() & d.hospital_expire_flag.eq(0))].reset_index(drop=True)
export(m.impute(z,'discharge_home'),'orig_home',1)
res=[]
for oc in ['in_hospital_mortality','discharge_home']:
 z=m.prep(a)
 if oc=='discharge_home':z=z[~(z.discharge_location.isna() & z.hospital_expire_flag.eq(0))]
 z=z[z[oc].notna()].reset_index(drop=True)
 assert not (z.hospital_expire_flag.eq(1)&z.discharge_home.eq(1)).any()
 mi=m.impute(z,oc);export(mi,'full_'+oc,1)
 fit=m.logit(mi,m.U.rcs_knots(z.age),oc,['fever'],'fever')
 res.append(dict(outcome=oc,n=len(z),events=z[oc].sum(),n1=z.fever.sum(),events1=z.loc[z.fever.eq(1),oc].sum(),OR=fit['or'],lower=fit['ci95'][0],upper=fit['ci95'][1],p=fit['p']))
 print(res[-1],flush=True);save(res,'full_binary_python')
