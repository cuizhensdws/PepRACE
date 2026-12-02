"""Equal-weight ensembles with no seed selection or label threshold fitting."""
import numpy as np

MODES=('single42','probability_mean','logit_mean','cnn_mean_then_retrieval')

def combine(probabilities,mode):
    p=np.asarray(probabilities)
    assert p.ndim==3 and p.shape[0]==3
    assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    if mode=='single42':return p[0]
    if mode=='probability_mean':return p.mean(0)
    if mode=='logit_mean':
        p=np.clip(p.astype(np.float64),1e-6,1-1e-6)
        z=(np.log(p)-np.log1p(-p)).mean(0)
        return 1/(1+np.exp(-z))
    raise ValueError(mode)
