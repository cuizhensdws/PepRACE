"""Query-only reliability and local-neighborhood fusion; no query label input."""
import numpy as np


RULES=('fixed','similarity','agreement','joint','local_band005','local_band015','positive_conservative')


def confidence_fusion(cnn_prob,train_labels,neighbor_positions,similarities,rule):
    """neighbor_positions index only the local training-label matrix; threshold0.5 and power4 retained."""
    assert rule in RULES
    assert neighbor_positions.shape==similarities.shape
    assert len(cnn_prob)==len(neighbor_positions)
    eligible=similarities>=.5
    nearest=similarities[:,0]
    if rule.startswith('local_band'):
        width=.05 if rule=='local_band005' else .15
        eligible &= similarities>=nearest[:,None]-width
    weights=np.where(eligible,similarities**4,0)
    den=weights.sum(1,keepdims=True)
    retrieval=(train_labels[neighbor_positions]*weights[:,:,None]).sum(1)/np.maximum(den,1e-12)
    # Float32 weight sums can yield a vote fraction a few ulps above 1.
    # Keep the legacy fixed reference bitwise, canonicalize new confidence rules.
    if rule!='fixed':retrieval=np.clip(retrieval,0,1)
    covered=den[:,0]>0
    certainty=np.abs(2*retrieval-1)
    if rule in ('fixed','local_band005','local_band015'):
        alpha=np.full_like(retrieval,.5)
    elif rule=='similarity':
        alpha=np.broadcast_to(np.minimum(nearest,.75)[:,None],retrieval.shape)
    elif rule=='agreement':
        alpha=.25+.5*certainty
    elif rule=='joint':
        sim_conf=np.clip((nearest-.5)/.5,0,1)
        alpha=.25+.5*sim_conf[:,None]*certainty
    else:
        # Sparse source annotation can omit positives: damp negative transfers.
        alpha=np.where(retrieval>=cnn_prob,.5,.25)
    result=np.where(covered[:,None],(1-alpha)*cnn_prob+alpha*retrieval,cnn_prob)
    if rule!='fixed':result=np.clip(result,0,1)
    return result,{'covered':covered,'retrieval_prob':retrieval,'alpha':alpha,'eligible_neighbor_count':eligible.sum(1)}
