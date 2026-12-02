"""Baseline CNN with lightweight position-aware/multistatistic residual readout."""
import torch
from torch import nn
from train_multiscale_cnn import MultiScaleCNN


def readout_statistics(h,lengths,kernel_size,variant):
    """h[B,C,T] is ReLU response; bins refer to window centers on the real peptide."""
    valid=(lengths-kernel_size+1).clamp(min=0)
    starts=torch.arange(h.shape[-1],device=h.device)
    mask=starts[None,:]<valid[:,None]
    def masked_max(selected):
        values=h.masked_fill(~selected[:,None,:],-torch.inf).amax(-1)
        return torch.where(selected.any(-1)[:,None],values,torch.zeros_like(values))
    maximum=masked_max(mask)
    extras=[]
    if variant in ('stats','combined'):
        denom=valid[:,None].clamp(min=1)
        extras.append((h*mask[:,None,:]).sum(-1)/denom)
        # Differentiable analogue of proportion of responses above a fixed threshold.
        extras.append((torch.sigmoid((h-1.)/0.5)*mask[:,None,:]).sum(-1)/denom)
    if variant in ('position','combined'):
        relative=(starts[None,:]+(kernel_size-1)/2)/(lengths[:,None]-1).clamp(min=1)
        for count in (2,4):
            bins=(relative*count).floor().long().clamp(0,count-1)
            for region in range(count):extras.append(masked_max(mask&(bins==region)))
    return maximum,torch.stack(extras,dim=-1)


class PositionStatsCNN(MultiScaleCNN):
    def __init__(self,num_labels,embedding_dim=64,channels=128,hidden_dim=128,dropout=0.5,variant='combined'):
        assert variant in ('stats','position','combined')
        super().__init__(num_labels,embedding_dim,channels,hidden_dim,dropout)
        self.variant=variant
        count={'stats':2,'position':6,'combined':8}[variant]
        self.readout_weights=nn.ParameterList([nn.Parameter(torch.zeros(channels,count)) for _ in self.kernels])

    def forward(self,x,lengths):
        e=self.embedding(x).transpose(1,2);pooled=[]
        for k,conv,weights in zip(self.kernels,self.convs,self.readout_weights):
            maximum,extras=readout_statistics(torch.relu(conv(e)),lengths,k,self.variant)
            pooled.append(maximum+(extras*weights[None,:,:]).sum(-1))
        return self.head(torch.cat(pooled,dim=1))
