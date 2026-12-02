"""Frozen ESM-2 last-layer residue mean, excluding padding and special tokens."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoTokenizer, EsmModel
from run_baselines import ROOT, load_dataset, dump


def residue_mean(hidden, attention, special):
    mask = attention.bool() & ~special.bool()
    return (hidden*mask.unsqueeze(-1)).sum(1)/mask.sum(1).clamp(min=1).unsqueeze(-1)


def encode(model, tokenizer, seqs, device):
    batch = tokenizer(seqs,padding=True,truncation=False,return_special_tokens_mask=True,return_tensors='pt')
    special = batch.pop('special_tokens_mask').to(device)
    batch = {k:v.to(device) for k,v in batch.items()}
    lengths = ((batch['attention_mask'].bool()) & ~special.bool()).sum(1).cpu().tolist()
    if lengths != list(map(len,seqs)):
        raise ValueError('Tokenization did not preserve residue counts')
    with torch.inference_mode():
        hidden = model(**batch).last_hidden_state
        return residue_mean(hidden,batch['attention_mask'],special).cpu().numpy()


def main(args):
    torch.set_num_threads(4)
    torch.manual_seed(42)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    path = ROOT/'checkpoints/esm2_t12_35M_UR50D'
    tokenizer = AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    model = EsmModel.from_pretrained(path,local_files_only=True,trust_remote_code=False,
                                      add_pooling_layer=False).to(device).eval()
    for parameter in model.parameters(): parameter.requires_grad_(False)
    # Padding invariance is essential to make cached sequence features reproducible.
    a = encode(model,tokenizer,['ACDEFGHIK'],device)[0]
    b = encode(model,tokenizer,['ACDEFGHIK','ACDEFGHIKLMNPQRSTVWY'*3],device)[0]
    error = float(np.max(np.abs(a-b)))
    if not np.allclose(a,b,atol=1e-4,rtol=1e-4):
        raise ValueError(f'Padding invariance failed: {error}')
    for name in args.datasets:
        seqs, _, _, _, _ = load_dataset(name)
        output = ROOT/'features'/f'{name}_esm35m.npz'
        output.parent.mkdir(exist_ok=True)
        if output.exists():
            cache=np.load(output,allow_pickle=False)
            if np.array_equal(cache['sequences'],seqs):
                print(name,'using existing features',flush=True);continue
            raise ValueError('Existing embedding cache differs')
        start = time.perf_counter()
        x = np.zeros((len(seqs),model.config.hidden_size),dtype=np.float32)
        order = sorted(range(len(seqs)),key=lambda i:len(seqs[i]))
        for offset in range(0,len(order),args.batch_size):
            ids=order[offset:offset+args.batch_size]
            x[ids]=encode(model,tokenizer,[seqs[i] for i in ids],device)
            if offset % (args.batch_size*20)==0:
                print(name,offset,'/',len(order),'elapsed',round(time.perf_counter()-start,1),flush=True)
        if not np.isfinite(x).all(): raise ValueError('Non-finite embeddings')
        np.savez_compressed(output,sequences=np.array(seqs),embeddings=x)
        dump(output.with_suffix('.json'),{'model':'facebook/esm2_t12_35M_UR50D',
            'source':json.loads((path/'source.json').read_text(encoding='utf8')),
            'device':device,'torch':torch.__version__,'transformers':transformers.__version__,
            'pooling':'last layer mean of residues only; padding/BOS/EOS excluded',
            'shape':list(x.shape),'truncated_sequences':0,'seconds':time.perf_counter()-start,
            'padding_invariance_max_abs_error':error,'batch_size':args.batch_size,
            'sequence_order_sha256':hashlib.sha256('\n'.join(seqs).encode()).hexdigest()})
        print(name,'saved features',x.shape,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--datasets',nargs='+',default=['MFBP','MFTP'])
    parser.add_argument('--batch-size',type=int,default=16)
    main(parser.parse_args())
