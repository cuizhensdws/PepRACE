"""Incremental scale/position routing on the complete combined-readout parent."""
import torch
from torch import nn
from position_stats_cnn import PositionStatsCNN,readout_statistics
from scale_position_routing_cnn import routed_pyramid


class ReadoutRoutingCNN(PositionStatsCNN):
    def __init__(self,num_labels,embedding_dim=64,channels=128,hidden_dim=128,dropout=0.5,variant='multiscale'):
        assert variant in ('single','multiscale')
        super().__init__(num_labels,embedding_dim,channels,hidden_dim,dropout,variant='combined')
        self.routing_variant=variant
        with torch.random.fork_rng(devices=[]):
            self.route_mixers=nn.ModuleList([nn.Conv1d(channels*9,channels,1,groups=channels,bias=False)
                                           for _ in self.kernels])
        for mixer in self.route_mixers:nn.init.zeros_(mixer.weight)

    def forward(self,x,lengths):
        e=self.embedding(x).transpose(1,2);pooled=[]
        for k,conv,readout_weights,mixer in zip(self.kernels,self.convs,self.readout_weights,self.route_mixers):
            h=torch.relu(conv(e));valid=(lengths-k+1).clamp(min=0)
            maximum,extras=readout_statistics(h,lengths,k,'combined')
            # Preserve the complete existing readout, including every learned coefficient.
            parent=maximum+(extras*readout_weights[None,:,:]).sum(-1)
            routed=routed_pyramid(h,valid,self.routing_variant)
            extra=mixer(routed.flatten(1,3)).amax(-1)
            pooled.append(parent+extra)
        return self.head(torch.cat(pooled,dim=1))
