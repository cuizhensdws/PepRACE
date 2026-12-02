"""ROMAN-inspired feature routing before global readout, not an exact ROMAN reproduction."""
import torch
from torch import nn
from torch.nn import functional as F
from train_multiscale_cnn import MultiScaleCNN


def lowpass_decimate(h,valid):
    mask=torch.arange(h.shape[-1],device=h.device)[None,:]<valid[:,None]
    kernel=h.new_tensor([0.25,0.5,0.25])[None,None,:].expand(h.shape[1],1,3)
    smooth=F.conv1d(h*mask[:,None,:],kernel,padding=1,groups=h.shape[1])
    # Filtered values outside the true sequence cannot re-enter at the next scale.
    return (smooth*mask[:,None,:])[:,:,::2],(valid+1)//2


def route_windows(h,valid):
    """Three overlapping half-length windows, each interpolated to 8 samples."""
    grid=h.new_tensor([0.,0.25,0.5])[:,None]+0.5*torch.linspace(0,1,8,device=h.device,dtype=h.dtype)[None,:]
    positions=(valid-1).clamp(min=0)[:,None,None]*grid[None,:,:]
    lower=positions.floor();alpha=positions-lower
    expanded=h[:,:,None,:].expand(-1,-1,3,-1)
    def gather(index):
        index=index.long().clamp(0,h.shape[-1]-1)
        return expanded.gather(-1,index[:,None,:,:].expand(-1,h.shape[1],-1,-1))
    out=gather(lower)*(1-alpha[:,None,:,:])+gather(lower+1)*alpha[:,None,:,:]
    return out*(valid>0)[:,None,None,None]


def routed_pyramid(h,valid,variant='multiscale'):
    mask=torch.arange(h.shape[-1],device=h.device)[None,:]<valid[:,None]
    h=h*mask[:,None,:]
    base=route_windows(h,valid)
    if variant=='single':
        return torch.stack([base,base,base],dim=2)
    assert variant=='multiscale'
    result=[base]
    for _ in range(2):
        h,valid=lowpass_decimate(h,valid)
        result.append(route_windows(h,valid))
    return torch.stack(result,dim=2) # [B, channel, scale, coarse-window, within-window]


class ScalePositionRoutingCNN(MultiScaleCNN):
    def __init__(self,num_labels,embedding_dim=64,channels=128,hidden_dim=128,dropout=0.5,variant='multiscale'):
        assert variant in ('single','multiscale')
        super().__init__(num_labels,embedding_dim,channels,hidden_dim,dropout)
        self.variant=variant
        with torch.random.fork_rng(devices=[]):
            # Channel ordering preserves original channel, then scale, then coarse position.
            self.route_mixers=nn.ModuleList([nn.Conv1d(channels*9,channels,1,groups=channels,bias=False)
                                           for _ in self.kernels])
        for mixer in self.route_mixers:nn.init.zeros_(mixer.weight)

    def forward(self,x,lengths):
        e=self.embedding(x).transpose(1,2);pooled=[]
        for k,conv,mixer in zip(self.kernels,self.convs,self.route_mixers):
            h=torch.relu(conv(e));valid=(lengths-k+1).clamp(min=0)
            mask=torch.arange(h.shape[-1],device=x.device)[None,:]<valid[:,None]
            values=h.masked_fill(~mask[:,None,:],-torch.inf).amax(-1)
            maximum=torch.where(valid[:,None]>0,values,torch.zeros_like(values))
            routed=routed_pyramid(h,valid,self.variant)
            mixed=mixer(routed.flatten(1,3)).amax(-1)
            pooled.append(maximum+mixed)
        return self.head(torch.cat(pooled,dim=1))
