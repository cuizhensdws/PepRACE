"""Local convolution plus lightweight dilated context before combined readout."""
import torch
from torch import nn
from position_stats_cnn import PositionStatsCNN,readout_statistics


class DilatedContext(nn.Module):
    def __init__(self,channels,dilation,bottleneck=16):
        super().__init__()
        self.reduce=nn.Conv1d(channels,bottleneck,1)
        self.context=nn.Conv1d(bottleneck,bottleneck,3,padding=dilation,dilation=dilation,groups=bottleneck)
        self.expand=nn.Conv1d(bottleneck,channels,1)
        nn.init.zeros_(self.expand.weight);nn.init.zeros_(self.expand.bias)

    def forward(self,h,valid):
        mask=(torch.arange(h.shape[-1],device=h.device)[None,:]<valid[:,None])[:,None,:]
        local=h*mask
        narrow=torch.relu(self.reduce(local))*mask
        context=torch.relu(self.context(narrow))*mask
        return torch.relu(local+self.expand(context))*mask


class GlobalLocalContextCNN(PositionStatsCNN):
    def __init__(self,num_labels,embedding_dim=64,channels=128,hidden_dim=128,dropout=.5,variant='d2'):
        assert variant in ('d2','d4')
        super().__init__(num_labels,embedding_dim,channels,hidden_dim,dropout,variant='combined')
        self.context_variant=variant
        # Preserve the parent's initial tensors and subsequent RNG / dropout schedule.
        with torch.random.fork_rng(devices=[]):
            self.contexts=nn.ModuleList([DilatedContext(channels,int(variant[1:])) for _ in self.kernels])

    def forward(self,x,lengths):
        e=self.embedding(x).transpose(1,2);pooled=[]
        for k,conv,w,context in zip(self.kernels,self.convs,self.readout_weights,self.contexts):
            h=torch.relu(conv(e));h=context(h,(lengths-k+1).clamp(min=0))
            maximum,extras=readout_statistics(h,lengths,k,'combined')
            pooled.append(maximum+(extras*w[None,:,:]).sum(-1))
        return self.head(torch.cat(pooled,dim=1))
