from common import *
m=load('02_models.py')
a,d=get_main(); h=pd.read_csv(C/'extra.csv')
base=pd.read_parquet(SHARED_CACHE/'analysis.parquet')
c=db()
# Rebuild the cohort from ICU admission to include patients without a temperature in the first 48 hours after hospital arrival.
b=base[(base.dischtime>base.intime+pd.Timedelta(hours=48)) & (base.deathtime.isna() | (base.deathtime>base.intime+pd.Timedelta(hours=48)))].copy()
c.register('b',b[['hadm_id','intime']])
t=c.sql(f"""with t as (select hadm_id,case when itemid=223761 then (valuenum-32)*5/9 else valuenum end tc from '{M}/icu/chartevents.parquet' join b using(hadm_id) where itemid in (223761,223762) and charttime between intime and intime+interval 48 hour) select hadm_id, max(tc) tmax, count(*) n_temp from t where tc between 32 and 43 group by hadm_id""").df()
r=b.merge(t,on='hadm_id')
r=r[r.functional_outcome.notna()].copy()
r['fever']=r.tmax.ge(38.3).astype(int);r['log_n_temp']=np.log(r.n_temp)
r['temp_cat']='unneeded';r['fever_burden']='unneeded'
print('ICU',len(b),len(t),len(r),len(r[~r.hadm_id.isin(d.hadm_id)]),flush=True)
checks=[]
def fit(name,z):
 z=m.prep(z.reset_index(drop=True));z.functional_outcome=z.functional_outcome.astype(int)
 im=m.impute(z,'functional_outcome')
 fit,fs=m.po(im,m.U.rcs_knots(z.age),['fever'],'fever')
 checks.append(dict(model=name,n=len(z),fever=int(z.fever.sum()),OR=fit['or'],lower=fit['ci95'][0],upper=fit['ci95'][1],p=fit['p'],maxabs=max(abs(f['params']).max() for f in fs)))
 save(checks,'targeted_mi');print(checks[-1],flush=True)
fit('icu_rebuilt',r)
fit('trauma',d[d.disease_type=='traumatic'])
fit('strict375',d.assign(fever=h.f375.astype(int)))
fit('complete24',d.assign(fever=h.f24.astype(int))[h.avail24])
fit('adequate_sampled',d.assign(fever=h.sampled.astype(int))[h.adequate])
fit('adequate_sampled_newcount',d.assign(fever=h.sampled.astype(int),log_n_temp=np.log(h.blocks))[h.adequate])
fit('full8_sampled',d.assign(fever=h.sampled.astype(int))[h.blocks.eq(8)])
fit('full8_sampled_newcount',d.assign(fever=h.sampled.astype(int),log_n_temp=np.log(h.blocks))[h.blocks.eq(8)])
