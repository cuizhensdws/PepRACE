"""Train MFTP parent seeds with the MFBP-selected retrieval rule already locked."""
import json
from argparse import Namespace
from run_baselines import ROOT
from train_global_local_context_cnn import train

if __name__=='__main__':
    plan=json.loads((ROOT/'results/mftp_retrieval_transfer_registration.json').read_text(encoding='utf8'))
    assert plan['seeds']==[42,43,44] and plan['no_mftp_parameter_tuning']
    assert (plan['k'],plan['min_similarity'],plan['alpha'],plan['weight_power'])==(3,.5,.5,4)
    for seed in (43,44):
        print('MFTP_TRANSFER_SEED',seed,flush=True)
        train('MFTP',Namespace(protocol='original_clean',seed=seed,variant='d4'))
