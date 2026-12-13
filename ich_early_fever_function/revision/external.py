from common import *
m=load('02_models.py')
e=pd.read_parquet(P/'cache/eicu_analysis.parquet')
r=[]
for g in ['traumatic','spontaneous']:
 z=e[e.disease_type_cat.eq(g)].reset_index(drop=True)
 for oc in ['in_hospital_mortality','discharge_home']:
  print(g,oc,pd.crosstab(z.fever,z[oc]).to_dict(),flush=True)
 res=m.eicu(z)
 for oc,fit in res.items():
  t=z[z[oc].notna()]
  r.append(dict(sample=g,oc=oc,n=len(t),events=fit['events'],hospitals=fit['hospitals'],n1=fit['fever_n'],events1=int(t.loc[t.fever==1,oc].sum()),OR=fit['or'],lo=fit['ci95'][0],hi=fit['ci95'][1],p=fit['p']))
  save(r,'eicu_by_dx')
  print(r[-1],flush=True)
