"""Train-only top128 recall with coverage guarded Smith-Waterman evidence."""
import numpy as np
import parasail
from blosum_retrieval import build_candidates, predict_from_candidates

MODES=('current32','global128','local_cov060','local_cov080','hybrid_cov060')

def local_evidence(query,target):
    r=parasail.sw_trace_scan_32(query,target,11,1,parasail.blosum62)
    if r.saturated:raise ArithmeticError('Local alignment saturated')
    a,b=r.traceback.query,r.traceback.ref
    nq=sum(c!='-' for c in a);nt=sum(c!='-' for c in b)
    mat=parasail.blosum62.matrix;mapper=parasail.blosum62.mapper
    def selfscore(s):return sum(int(mat[mapper[ord(c)],mapper[ord(c)]]) for c in s)
    score=float(np.clip(r.score/np.sqrt(selfscore(query)*selfscore(target)),0,1))
    return score,min(nq/len(query),nt/len(target)),min(nq,nt)

def build_expanded(queries,train):
    c=build_candidates(queries,train,recall=128)
    local=np.empty_like(c['blosum_similarity']);coverage=np.empty_like(local);length=np.empty_like(local,dtype=np.int32)
    for i,q in enumerate(queries):
        for j,p in enumerate(c['positions'][i]):
            local[i,j],coverage[i,j],length[i,j]=local_evidence(q,train[p])
    return dict(c,local_similarity=local,coverage=coverage,aligned_length=length)

def predict(cnn,labels,c,mode,parent_mode):
    assert mode in MODES
    base={key:c[key][:,:32] for key in ('positions','edit_similarity','blosum_similarity')}
    current,diag=predict_from_candidates(cnn,labels,base,parent_mode)
    if mode=='current32':return current,diag
    if mode=='global128':return predict_from_candidates(cnn,labels,c,parent_mode)
    score=c['local_similarity'] if mode.startswith('local') else .5*(c['local_similarity']+c['blosum_similarity'])
    cutoff=.8 if mode=='local_cov080' else .6
    eligible=(c['edit_similarity']>=.3)&(score>=.4)&(c['coverage']>=cutoff)&(c['aligned_length']>=5)
    order=np.argsort(-np.where(eligible,score,-np.inf),axis=1,kind='stable')[:,:3]
    pos=np.take_along_axis(c['positions'],order,1)
    weights=np.where(np.take_along_axis(eligible,order,1),np.take_along_axis(score,order,1)**4,0)
    den=weights.sum(1,keepdims=True);covered=den[:,0]>0
    vote=np.clip((labels[pos]*weights[:,:,None]).sum(1)/np.maximum(den,1e-12),0,1)
    alpha=np.where(vote>=cnn,.5,.25)
    out=np.where(covered[:,None],np.clip((1-alpha)*cnn+alpha*vote,0,1),current)
    return out,{'covered':covered,'fallback_to_current':~covered}
