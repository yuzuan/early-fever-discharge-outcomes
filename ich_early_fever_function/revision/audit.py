from common import *
import hashlib,importlib.metadata as meta
def tab(name):return pd.read_csv(O/(name+'.csv'))
chk=[]
def verify(k,value):
 chk.append([k,bool(value)])
 if not value:raise AssertionError(k)
a,d=get_main()
s=tab('sensitivity').set_index('model');t=tab('targeted_mi')
old=json.loads((P/'results/02_models.json').read_text())
py=tab('python_ordinal');rp=tab('r_by_imputation');r=tab('r_independent').set_index('model')
m=load('02_models.py')
for name in ['n','fever']:verify('original_'+name,(len(d) if name=='n' else d.fever.sum())==old['sample'][name])
for key,f0 in [('original',py),('tight',tab('python_tight'))]:
 f=f0[f0.mi>0]
 est=m.U.rubin_pool(f.beta.tolist(),(f.se**2).tolist())
 verify(key+'_m',len(f)==20)
 verify(key+'_pooled_cor',abs(est['or']-(old['primary']['or'] if key=='original' else r.loc['main','OR']))<1e-6)
 verify(key+'_pooled_beta',abs(est['log_or']-r.loc['main','beta'])<(.0005 if key=='original' else 1e-6))
 verify(key+'_per_mi_se',abs(f0.se-rp.se).max()<3e-6)
 if key=='tight':
  verify('all_converged',f0.converged.all())
  verify('all_beta_tight',abs(f0.beta-rp.beta).max()<1e-6)
  verify('all_ll_tight',abs(f0.loglik-rp.loglik).max()<1e-6)
 else:verify('imputations_match',py.regen_max_diff.max()==0)
for n,oc in [('same','in_hospital_mortality'),('orig_home','discharge_home')]:
 verify(n,abs(r.loc[n,'OR']-old['secondary_outcomes'][oc]['or'])<1e-6)
 row=tab('full_binary_python').set_index('outcome').loc[oc]
 verify('full_'+n,abs(row.OR-r.loc['full_'+oc,'OR'])<1e-6 and row.n==r.loc['full_'+oc,'n'])
for item in tab('extra_python').itertuples():
 verify(item.model,abs(s.loc[item.model,'OR']-item.OR)<.002 and s.loc[item.model,'n']==item.n)
verify('extra_all',len(tab('extra_python'))==3)
verify('independent_targets',len(t)==8 and t.maxabs.max()<10)
verify('flow',tab('flow').groupby('db').n.sum().to_dict()=={'M':2616,'E':4192})
verify('five_levels',sum(d.functional_outcome==4)==386)
verify('spline_total',tab('temp_hist').n.sum()==len(d))
verify('outcome_loss',tab('notes').query('included==False').n.sum()==296)
verify('coverage',tab('coverage').n.sum()==len(d))
verify('eicu',len(tab('eicu_monitor'))==6 and len(tab('eicu_by_dx'))==4)
verify('check_sparse',list(s.index[s.maxcoeff.gt(10)])==['motor1-3'])
verify('pure_motor',tab('monitor_motor').maxcoeff.max()<10)
s['report_status']=np.where(s.index=='motor1-3','exclude_separation_use_pure_motor','estimated')
s.reset_index().to_csv(O/'sensitivity.csv',index=False)
verify('score',s.maxscore.max()<.001)
verify('fixed_groups',all(s.loc[l,'n']==s.loc[v,'n'] for l,v in [('sev_first','sev_base'),('land12_sev','land12_base'),('three_each_all','three_each_sampled'),('trauma_sev','trauma_matched'),('ich_sev','ich_matched'),('survivor_sev','survivor_base')]))
verify('outcome_source',tab('notes').reclassified_or_lost.sum()==0)
verify('imputation_count',(s.m==20).all())
for name in ['M','E']:
 z=tab('monitor').query('db==@name')
 verify('site_'+name,(z.core+z.peripheral+z.unknown==z.readings).all())
for k in ['r_independent','targeted_mi','eicu_by_dx','eicu_monitor','sensitivity','monitor_motor']:
 x=tab(k)
 verify('ci_'+k,((x.OR>x.iloc[:,x.columns.get_loc('OR')+1])&(x.OR<x.iloc[:,x.columns.get_loc('OR')+2])).all())
save([dict(check=k,passed=v) for k,v in chk],'audit')
print(len(chk),'passed')
import platform
(O/'env.txt').write_text('Python '+platform.python_version()+'\n'+'\n'.join(n+'=='+meta.version(n) for n in ['pandas','numpy','scipy','duckdb','scikit-learn','statsmodels','pyarrow']),encoding='utf8')
files=[P/'scripts/01_build.py',P/'scripts/02_models.py',m.SHARED_SCRIPTS/'_model_utils.py',m.SHARED_SCRIPTS/'04_eicu_replication.py',P/'results/02_models.json']
save([dict(source=f.parent.parent.name+'/'+f.parent.name+'/'+f.name,sha256=hashlib.sha256(f.read_bytes()).hexdigest()) for f in files],'inputs')
