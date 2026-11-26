"""Deterministic CPU neural rankers and portable NumPy serialization."""
import copy
import io
import numpy as np
from scipy.special import ndtri
import torch
from torch import nn

torch.set_num_threads(6)
try:torch.set_num_interop_threads(1)
except RuntimeError:pass

class Ranker(nn.Module):
    def __init__(self,n_features):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(n_features,128),nn.GELU(),nn.Dropout(.15),nn.Linear(128,128),nn.GELU())
        self.decoder=nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Dropout(.15),nn.Linear(64,4))
    def forward(self,x):
        logits=self.decoder(self.encoder(x))
        return (logits.softmax(-1)*torch.tensor([0.,1.,3.,7.])).sum(-1),logits

def fit_transform(frame):
    a=frame.to_numpy(dtype=np.float32);out=np.empty_like(a);knots={}
    for c in range(a.shape[1]):
        values,counts=np.unique(a[:,c],return_counts=True)
        probs=(np.cumsum(counts)-counts/2)/len(a)
        if len(values)>1000:
            ix=np.unique(np.linspace(0,len(values)-1,1000).astype(int));values=values[ix];probs=probs[ix]
        mapped=ndtri(np.clip(probs,.001,.999)).astype(np.float32)
        out[:,c]=np.interp(a[:,c],values,mapped)
        knots[f'values_{c}']=values;knots[f'mapped_{c}']=mapped
    return out,knots

def transform(frame,knots):
    a=frame.to_numpy(dtype=np.float32);out=np.empty_like(a)
    for c in range(a.shape[1]):out[:,c]=np.interp(a[:,c],knots[f'values_{c}'],knots[f'mapped_{c}'])
    return out

def fit(data,frame,spec):
    torch.manual_seed(spec['seed']);np.random.seed(spec['seed']);torch.use_deterministic_algorithms(True)
    x,knots=fit_transform(frame)
    groups=data.groupby('QueryId',sort=False).size().to_numpy()
    rows=np.repeat(np.arange(len(groups)),groups)
    positions=np.arange(len(x))-np.repeat(np.r_[0,np.cumsum(groups)[:-1]],groups)
    a=np.zeros((len(groups),max(groups),x.shape[1]),dtype=np.float32)
    labels=np.zeros((len(groups),max(groups)),dtype=np.int64);mask=np.zeros_like(labels,dtype=bool)
    a[rows,positions]=x;labels[rows,positions]=data.Label.to_numpy();mask[rows,positions]=True
    a=torch.from_numpy(a);labels=torch.from_numpy(labels);mask=torch.from_numpy(mask)
    model=Ranker(x.shape[1]);ema=copy.deepcopy(model)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.01)
    generator=torch.Generator().manual_seed(spec['seed'])
    for epoch in range(spec['iterations']):
        model.train();order=torch.randperm(len(a),generator=generator)
        for ix in order.split(64):
            optimizer.zero_grad(set_to_none=True);scores,logits=model(a[ix]);m=mask[ix];yy=labels[ix]
            ce=nn.functional.cross_entropy(logits[m],yy[m],label_smoothing=.02)
            if spec['objective']=='class':loss=ce
            else:
                gain=(2.**yy-1)*m;target=gain/gain.sum(1,keepdim=True).clamp_min(1)
                loss=-(target*nn.functional.log_softmax(scores.masked_fill(~m,-1e4),dim=1)).sum(1).mean()+.1*ce
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.)
            optimizer.step()
        with torch.no_grad():
            for ep,mp in zip(ema.parameters(),model.parameters()):
                ep.mul_(.8).add_(mp,alpha=.2) if epoch>=3 else ep.copy_(mp)
    chosen=ema if spec['ema'] else model
    chosen.eval()
    return chosen,knots

def predict(model,frame,knots):
    x=torch.from_numpy(transform(frame,knots));result=[];model.eval()
    with torch.no_grad():
        for part in x.split(4096):result.append(model(part)[0].numpy())
    return np.concatenate(result)

def dumps(model,knots):
    buf=io.BytesIO();arrays={'state_'+k:v.detach().numpy() for k,v in model.state_dict().items()}
    arrays.update(knots);np.savez_compressed(buf,**arrays);return buf.getvalue()

def loads(blob,n_features):
    arrays=np.load(io.BytesIO(blob),allow_pickle=False);model=Ranker(n_features)
    model.load_state_dict({k[6:]:torch.from_numpy(arrays[k]) for k in arrays.files if k.startswith('state_')})
    return model,{k:arrays[k] for k in arrays.files if not k.startswith('state_')}
