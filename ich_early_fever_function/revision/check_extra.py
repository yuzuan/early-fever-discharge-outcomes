from common import *
m=load('02_models.py')
e=pd.read_parquet(P/'cache/eicu_analysis.parquet')
r=[]
for g in ['spontaneous','traumatic']:
 z=e[e.disease_type_cat.eq(g)].reset_index(drop=True)
 for oc in ['in_hospital_mortality','discharge_home']:
  q=z[z[oc].notna()].reset_index(drop=True)
  X=pd.DataFrame(dict(fever=q.fever,age=(q.age_numeric-q.age_numeric.mean())/10,motor_low=q.motor.between(1,3).astype(int),motor45=q.motor.between(4,5).astype(int),motor_missing=~q.motor.between(1,6),log_n_temp=q.log_n_temp)).astype(float)
  f=m.EICU_UTILS.fit_cluster_logistic(q[oc].astype(float),X,q.hospitalid)
  i=f['names'].index('fever');b=f['params'][i];se=np.sqrt(f['cov'][i,i])
  r.append(dict(grp=g,outcome=oc,n=len(q),events=q[oc].sum(),OR=np.exp(b),lo=np.exp(b-1.96*se),hi=np.exp(b+1.96*se),maxabs=max(abs(f['params']))))
save(r,'eicu_reduced')
# Check key R estimates in matched analysis populations.
z=pd.read_parquet(P/'cache/posthoc_imputed_m20.parquet')
h=pd.read_csv(C/'extra.csv');k=m.U.rcs_knots(z[z._imp.eq(1)].age)
sets=[s.reset_index(drop=True) for _,s in z.groupby('_imp')]
for q in sets:assert np.allclose(q.tmax,h.tmax)
def check(name,mask,new,extra):
 fs=[]
 for q in sets:
  t=q[mask].copy()
  if new:t['fever']=h.loc[mask,'sampled'].astype(float)
  x=m.design(t,k,['fever'])
  if extra:
   w=h.loc[mask]
   x=x.assign(sluggish=w.pupil.eq(1).astype(float),fixed=w.pupil.eq(2).astype(float),lowbp=w.bp.lt(90).astype(float),lowo2=w.o2.lt(90).astype(float))
  fs.append(m.U.fit_ordered(t,'functional_outcome',x))
 f=m.U.pool_parameter(fs,'fever')
 r.append(dict(model=name,n=len(t),OR=f['or'],lo=f['ci95'][0],hi=f['ci95'][1],p=f['p']))
 save(r,'extra_python');print(r[-1],flush=True)
r=[]
check('sev_first',h.sev & h.motor.ne('missing'),False,True)
check('three_each_all',h.adequate,False,False)
check('three_each_sampled',h.adequate,True,False)
