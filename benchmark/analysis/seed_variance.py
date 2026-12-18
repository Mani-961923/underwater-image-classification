import pandas as pd, numpy as np, re, glob
from scipy import stats
fs=['batch_A.csv','batch_B.csv','batch_C_mF1.csv','batch_D_mF1.csv']
d=pd.concat([pd.read_csv(f)[['run','clean_mF1']] for f in fs])
m=d.run.str.extract(r'^(resnet18|resnet50|convnext|eva02|dinov3_lora)_(\w+?)_improved_ce_none_s(\d+)$')
d=pd.concat([d,m.set_axis(['bb','ver','seed'],axis=1)],axis=1).dropna()
assert not d.duplicated(['bb','ver','seed']).any()
print('runs',len(d)); print(d.groupby(['bb','ver']).size().unstack())
p=d.pivot_table(index=['bb','seed'],columns='ver',values='clean_mF1')
rows=[]
for bb in ['resnet18','resnet50','convnext','eva02','dinov3_lora']:
  q=p.loc[bb]
  for v in ['clahe','mlle','semiuir','ssuie','cclnet']:
    dl=(q[v]-q['orig']).values; n=len(dl); mu=dl.mean(); sd=dl.std(ddof=1)
    t=stats.t.ppf(.975,n-1)*sd/np.sqrt(n); pv=stats.ttest_1samp(dl,0).pvalue
    d3=(q.loc[['42','1','2'],v]-q.loc[['42','1','2'],'orig']).mean()
    rows.append(dict(bb=bb,ver=v,mean=mu,sd=sd,lo=mu-t,hi=mu+t,p_t=pv,neg=(dl<0).sum(),d3=d3,perseed=' '.join(f'{x:+.3f}' for x in dl)))
r=pd.DataFrame(rows); pd.set_option('display.width',250)
print(r.round(4).to_string())
print('median seed SD of delta', r.sd.median(), 'range',r.sd.min(),r.sd.max())
r.to_csv('seed_level_deltas.csv',index=False)
