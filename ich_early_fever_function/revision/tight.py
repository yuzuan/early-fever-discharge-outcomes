from common import *
from statsmodels.miscmodels.ordinal_model import OrderedModel
m=load('02_models.py')
a,d=get_main();d=m.prep(d);k=m.U.rcs_knots(d.age)
mi=pd.read_parquet(P/'cache/posthoc_imputed_m20.parquet')
r=[]
for i,z in [(0,d.dropna(subset=m.IMP))]+list(mi.groupby('_imp')):
 x=m.design(z,k,['fever']);y=z.functional_outcome.astype(int)
 mod=OrderedModel(y,x,distr='logit')
 f=mod.fit(method='bfgs',gtol=1e-8,maxiter=1500,disp=False,cov_type='HC0')
 r.append(dict(mi=i,beta=f.params.iloc[0],se=f.bse.iloc[0],loglik=f.llf,converged=f.mle_retvals['converged'],score_norm=max(abs(f.mle_retvals['gopt']))))
 save(r,'python_tight')
