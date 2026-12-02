"""Train paired original CNN seeds after freezing the retrieval rule on seed42 validation."""
import json
from argparse import Namespace
from run_baselines import ROOT
from train_readout_routing_cnn import train

if __name__=='__main__':
    plan=json.loads((ROOT/'results/retrieval_trial_registration.json').read_text(encoding='utf8'))
    assert plan['seeds']==[42,43,44] and plan['no_retuning_on_seed43_44']
    for seed in (43,44):
        print('CONFIRMATION_SEED',seed,flush=True)
        train('MFBP',Namespace(protocol='original_clean',seed=seed,variant='single'))
