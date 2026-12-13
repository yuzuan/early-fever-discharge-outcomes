from common import *
m=load('02_models.py')
r=[]
for typ in ['nurse','matched','resampled']:
 z=pd.read_parquet(C/('nurse.parquet' if typ=='nurse' else 'eadequate.parquet'))
 if typ=='resampled':z['fever']=z.sampled.astype(int)
 for oc,f in m.eicu(z).items():
  r.append(dict(group=typ,oc=oc,n=f['n'],events=f['events'],n1=f['fever_n'],hospitals=f['hospitals'],OR=f['or'],low=f['ci95'][0],high=f['ci95'][1],p=f['p']))
  save(r,'eicu_monitor')
