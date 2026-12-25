import torch
from torch import nn

class AuxiliaryBranch(nn.Module):
    def __init__(self, kind, skeleton, hidden):
        super().__init__()
        self.kind=kind
        self.k=len(skeleton.edges)
        if kind=='gcn':
            a=torch.eye(self.k)
            for i,j in skeleton.pairs: a[i,j]=a[j,i]=1
            degree=a.sum(-1).rsqrt()
            self.register_buffer('adj',degree[:,None]*a*degree[None,:])
            self.node=nn.Linear(6,16)
            self.message=nn.Linear(16,16,bias=False)
            self.output=nn.Linear(self.k*16,hidden)
        elif kind=='cnn':
            dim=6*self.k+3*len(skeleton.roots)
            self.depthwise=nn.Conv1d(dim,dim,3,padding=1,groups=dim)
            self.output=nn.Conv1d(dim,hidden,1)
        else: raise ValueError(kind)
        nn.init.normal_(self.output.weight,std=1e-3)
        nn.init.zeros_(self.output.bias)

    def forward(self, encoded):
        if self.kind=='gcn':
            mask=encoded['edge_valid'][:,None,:,None]
            x=torch.cat((encoded['u'],encoded['omega']*.04),-1)*mask
            h=self.node(x)*mask
            h=(h+torch.nn.functional.silu(self.message(torch.matmul(self.adj,h))))*mask
            return self.output(h.flatten(2))
        x=encoded['features'].transpose(1,2)
        return self.output(torch.nn.functional.silu(self.depthwise(x))).transpose(1,2)
