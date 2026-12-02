"""Train-only cross-fitted multiview retrieval calibration, no CNN fitting."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from blosum_retrieval import build_candidates
from expanded_alignment_retrieval import local_evidence

MODES=('current','diag_c01','full_c001','full_c01','full_c1')

def candidates(queries,train):
    c=build_candidates(queries,train,recall=32)
    loc=np.empty_like(c['blosum_similarity']);cov=np.empty_like(loc);length=np.empty_like(loc,dtype=np.int32)
    for i,q in enumerate(queries):
        for j,p in enumerate(c['positions'][i]):loc[i,j],cov[i,j],length[i,j]=local_evidence(q,train[p])
    return dict(c,local_similarity=loc,coverage=cov,aligned_length=length)

def features(c,labels):
    """Three views, top3 score^4 votes, plus label-free confidence summaries."""
    c={k:v[:,:32] for k,v in c.items() if k in ('positions','edit_similarity','blosum_similarity','local_similarity','coverage','aligned_length')}
    votes=[];stats=[];covers=[]
    for view in ('edit','global','local'):
        if view=='edit':score=c['edit_similarity'];ok=score>=.5
        elif view=='global':score=c['blosum_similarity'];ok=(c['edit_similarity']>=.3)&(score>=.4)
        else:score=c['local_similarity'];ok=(c['edit_similarity']>=.3)&(score>=.4)&(c['coverage']>=.6)&(c['aligned_length']>=5)
        order=np.argsort(-np.where(ok,score,-np.inf),axis=1,kind='stable')[:,:3]
        pos=np.take_along_axis(c['positions'],order,1);sc=np.take_along_axis(score,order,1);valid=np.take_along_axis(ok,order,1)
        w=np.where(valid,sc**4,0);den=w.sum(1,keepdims=True);covered=den[:,0]>0
        vote=np.clip((labels[pos]*w[:,:,None]).sum(1)/np.maximum(den,1e-12),0,1)
        votes.append(vote);covers.append(covered)
        stats.append(np.column_stack((covered,np.where(covered,sc[:,0],0),valid.sum(1)/3)))
    return np.concatenate(votes+stats,axis=1),np.any(covers,axis=0)

def label_features(x,label,nlabels,mode):
    if mode.startswith('diag'):
        inds=[label,nlabels+label,2*nlabels+label]
        v=x[:,inds];s=x[:,3*nlabels:]
        return np.column_stack((v,v*v,s,v[:,0]*s[:,1],v[:,1]*s[:,4],v[:,2]*s[:,7]))
    return np.column_stack((x,x[:,:3*nlabels]**2))

class RetrievalCalibrator:
    def __init__(self,mode):
        assert mode in MODES[1:];self.mode=mode
    def fit(self,x,y,covered):
        self.nlabels=y.shape[1];self.models=[]
        c={'diag_c01':.1,'full_c001':.01,'full_c01':.1,'full_c1':1.}[self.mode]
        assert covered.any()
        for j in range(self.nlabels):
            target=y[covered,j]
            if len(np.unique(target))==1:self.models.append(float(target[0]));continue
            model=make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=1500,random_state=42))
            model.fit(label_features(x[covered],j,self.nlabels,self.mode),target);self.models.append(model)
        return self
    def predict(self,x):
        return np.column_stack([np.full(len(x),m) if isinstance(m,float) else m.predict_proba(label_features(x,j,self.nlabels,self.mode))[:,1] for j,m in enumerate(self.models)])

def fuse(cnn,current,q,covered):
    alpha=np.where(q>=cnn,.5,.25)
    return np.where(covered[:,None],np.clip((1-alpha)*cnn+alpha*q,0,1),current)
