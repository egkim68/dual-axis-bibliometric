"""Alternative closed-form interval: expected rank evaluated at RP -/+ 1.96 SE of the journal (other journals at their observed RP).
Coverage of the true rank in the known-truth simulation (independent articles, 100 replications): overall, 5th percentile and minimum over journals.
Output: output/expected_rank_alternative.csv"""
import sys; sys.path.insert(0,"python")
import numpy as np, pandas as pd
from scipy.stats import rankdata, norm
from common import FIELDS, load_articles
rng=np.random.default_rng(5)
def draw(mean,var,size):
    var=np.minimum(var,0.9*mean*(1-mean)); k=mean*(1-mean)/var-1; return rng.beta(mean*k,(1-mean)*k,size)
def alt(rp,se):
    n=len(rp); lo=np.empty(n); hi=np.empty(n)
    for i in range(n):
        o=np.arange(n)!=i
        er=lambda x: 1+(1-norm.cdf((x-rp[o])/se[o])).sum()
        lo[i]=er(rp[i]+1.96*se[i]); hi[i]=er(rp[i]-1.96*se[i])
    return np.clip(np.rint(lo),1,n),np.clip(np.rint(hi),1,n)
A=load_articles(); rows=[]
for f in FIELDS:
    g=A[A.field==f].groupby("journal")["u"]; th=g.mean().to_numpy(); s=g.std().to_numpy(); N=g.size().to_numpy(); n=len(th); tr=rankdata(-th); c=np.zeros(n); w=[]
    R=100
    for _ in range(R):
        rp=np.empty(n); se=np.empty(n)
        for i in range(n):
            u=draw(th[i],s[i]**2,N[i]); rp[i]=u.mean(); se[i]=u.std(ddof=1)/np.sqrt(N[i])
        lo,hi=alt(rp,se); c+=(tr>=lo)&(tr<=hi)
    c/=R; rows.append((f,round(c.mean(),3),round(np.quantile(c,.05),3),round(c.min(),3))); print(rows[-1],flush=True)

pd.DataFrame(rows,columns=['field','coverage','journal_cov_p5','journal_cov_min']).to_csv('output/expected_rank_alternative.csv',index=False)
