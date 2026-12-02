"""Two-stage train-only retrieval: edit recall, affine global BLOSUM62 reranking."""
import numpy as np
import parasail
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
from confidence_retrieval_fusion import confidence_fusion

MODES=('current','blosum_rerank','mixed_rerank','expand040','expand050')


def normalized_global_score(query,target,gap_open=11,gap_extend=1):
    result=parasail.nw_scan_32(query,target,gap_open,gap_extend,parasail.blosum62)
    if result.saturated:raise ArithmeticError('Alignment score saturated')
    mapper=parasail.blosum62.mapper;matrix=parasail.blosum62.matrix
    def selfscore(s):return sum(int(matrix[mapper[ord(a)],mapper[ord(a)]]) for a in s)
    return float(np.clip(result.score/np.sqrt(selfscore(query)*selfscore(target)),0,1))


def build_candidates(query_sequences,train_sequences,recall=32):
    assert len(train_sequences)>0 and len(query_sequences)>0
    similarity=process.cdist(list(query_sequences),list(train_sequences),scorer=Levenshtein.normalized_similarity,dtype=np.float32,workers=4)
    positions=np.argsort(-similarity,axis=1,kind='stable')[:,:min(recall,len(train_sequences))]
    edit=np.take_along_axis(similarity,positions,axis=1)
    alignment=np.empty_like(edit,dtype=np.float64)
    for i,q in enumerate(query_sequences):
        for j,p in enumerate(positions[i]):alignment[i,j]=normalized_global_score(q,train_sequences[p])
    return {'positions':positions,'edit_similarity':edit,'blosum_similarity':alignment}


def predict_from_candidates(cnn_prob,train_labels,candidates,mode):
    assert mode in MODES
    pos=candidates['positions'];edit=candidates['edit_similarity'];blosum=candidates['blosum_similarity']
    assert pos.shape==edit.shape==blosum.shape and pos.shape[0]==len(cnn_prob)
    k=min(3,pos.shape[1])
    current,original=confidence_fusion(cnn_prob,train_labels,pos[:,:k],edit[:,:k],'positive_conservative')
    if mode=='current':return current,{'covered':original['covered'],'fallback_to_current':~original['covered']}
    if mode=='blosum_rerank':
        score=blosum;eligible=(edit>=.5)&(blosum>0)
    elif mode=='mixed_rerank':
        score=.5*(edit+blosum);eligible=(edit>=.5)&(blosum>0)
    else:
        score=blosum;cutoff=.4 if mode=='expand040' else .5
        eligible=(edit>=.3)&(blosum>=cutoff)
    rank=np.where(eligible,score,-np.inf)
    # Stable ties preserve edit rank, then original training index ordering.
    order=np.argsort(-rank,axis=1,kind='stable')[:,:k]
    chosen_pos=np.take_along_axis(pos,order,axis=1)
    chosen_score=np.take_along_axis(score,order,axis=1)
    chosen_eligible=np.take_along_axis(eligible,order,axis=1)
    weights=np.where(chosen_eligible,chosen_score**4,0)
    denominator=weights.sum(1,keepdims=True)
    vote=(train_labels[chosen_pos]*weights[:,:,None]).sum(1)/np.maximum(denominator,1e-12)
    vote=np.clip(vote,0,1);covered=denominator[:,0]>0
    alpha=np.where(vote>=cnn_prob,.5,.25)
    fused=(1-alpha)*cnn_prob+alpha*vote
    result=np.where(covered[:,None],np.clip(fused,0,1),current)
    return result,{'covered':covered,'fallback_to_current':~covered,'selected_positions':chosen_pos,
                   'selected_score':chosen_score,'selected_eligible':chosen_eligible,'retrieval_prob':vote}
