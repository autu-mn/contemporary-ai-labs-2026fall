"""CIFAR-10 experiments. Test access requires a completed, frozen suite."""
import argparse, csv, io, json, os, random, time, platform, hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms as T, models
from torchvision.transforms import functional as TF

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs'
KINDS = ['noise','blur','brightness','occlusion']
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(int(os.environ.get('LAB3_THREADS', '4')))
WORKERS = int(os.environ.get('LAB3_WORKERS', '4' if os.name != 'nt' else '0'))
EXPERIMENTS = ['E0','E1','E2','E3','R0','R1']
RUNS = [('E0',42),('E1',42),('E2',42)] + [
    (exp,seed) for seed in [42,43,44] for exp in ['E3','R0','R1']
]

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def atomic_checkpoint(state, path):
    temporary=path.with_suffix('.tmp')
    torch.save(state,temporary); os.replace(temporary,path)

def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary=path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    os.replace(temporary,path)

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def perturb(x, kind, level, generator=None):
    if kind == 'noise': return (x + torch.randn(x.shape, generator=generator)*[.02,.05,.1][level]).clamp(0,1)
    if kind == 'blur': return TF.gaussian_blur(x, [5,5], [.5,1,1.5][level])
    if kind == 'brightness': return x * [.85,.65,.45][level]
    if kind == 'occlusion':
        x=x.clone(); size=[4,8,12][level]
        row,col=torch.randint(0,33-size,(2,),generator=generator).tolist()
        x[:,row:row+size,col:col+size]=x.mean((1,2),keepdim=True)
        return x
    if kind == 'jpeg':
        buffer=io.BytesIO(); TF.to_pil_image(x).save(buffer,format='JPEG',quality=[80,50,20][level]); buffer.seek(0)
        from PIL import Image
        return TF.to_tensor(Image.open(buffer).convert('RGB'))
    return x

def prepare():
    ds=datasets.CIFAR10(ROOT/'data',train=True,download=True)
    datasets.CIFAR10(ROOT/'data',train=False,download=True)
    rng=np.random.default_rng(42); parts={'train':[],'val':[],'cal':[]}
    for c in range(10):
        ix=rng.permutation(np.flatnonzero(np.array(ds.targets)==c))
        for name,ids in zip(parts,[ix[:4500],ix[4500:4750],ix[4750:]]): parts[name].extend(ids.tolist())
    save(OUT/'split.json',parts)

class Data(Dataset):
    def __init__(self, split, exp='E0', target=None, corruption=None):
        self.base=datasets.CIFAR10(ROOT/'data',train=split!='test',download=False)
        self.ids=list(range(10000)) if split=='test' else json.loads((OUT/'split.json').read_text())[split]
        self.aug=split=='train' and exp!='E0'; self.exp=exp; self.target=target; self.corruption=corruption
    def __len__(self): return len(self.ids)
    def __getitem__(self,index):
        idx=self.ids[index]; image,label=self.base[idx]
        if self.aug: image=T.RandomHorizontalFlip()(T.RandomCrop(32,padding=4)(image))
        x=TF.to_tensor(image)
        if self.aug and self.exp in ['R0','R1'] and random.random()<.5:
            weights=[.5 if k==self.target else 1/6 for k in KINDS] if self.exp=='R1' else None
            x=perturb(x,random.choices(KINDS,weights=weights)[0],random.randrange(2))
        if self.corruption:
            gen=torch.Generator().manual_seed(100000+idx)
            x=perturb(x,*self.corruption,generator=gen)
        return (x-.5)/.5,label

def model(exp):
    if exp in ['E3','R0','R1']:
        net=models.resnet18(weights=None,num_classes=10)
        net.conv1=nn.Conv2d(3,64,3,1,1,bias=False); net.maxpool=nn.Identity()
        return net
    layers=[]; before=3
    for width in [32,64,128]:
        for _ in range(2): layers += [nn.Conv2d(before,width,3,padding=1,bias=False),nn.BatchNorm2d(width),nn.ReLU()]; before=width
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers,nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(.3),nn.Linear(128,10))

def loader(split,exp='E0',target=None,corruption=None,batch=128):
    return DataLoader(Data(split,exp,target,corruption),batch_size=batch,shuffle=split=='train',num_workers=WORKERS,pin_memory=DEVICE=='cuda')

@torch.no_grad()
def predict(net, batches):
    net.eval(); logits=[]; labels=[]
    for x,y in batches: logits.append(net(x.to(DEVICE)).cpu()); labels.append(y)
    return torch.cat(logits),torch.cat(labels)

def load_model(exp,seed):
    net=model(exp).to(DEVICE)
    net.load_state_dict(torch.load(OUT/f'{exp}_{seed}'/'best.pt',map_location=DEVICE,weights_only=False)['model'])
    return net

def train(exp,seed=42,epochs=100,smoke=False,batch=128):
    if not smoke and (OUT/'frozen.json').exists(): raise RuntimeError('Suite frozen: further training forbidden')
    seed_all(seed); folder=OUT/'smoke' if smoke else OUT
    folder=folder/f'{exp}_{seed}'; folder.mkdir(parents=True,exist_ok=True)
    target=json.loads((OUT/f'diagnosis_{seed}.json').read_text())['target'] if exp=='R1' else None
    cfg=dict(experiment=exp,seed=seed,epochs=epochs,batch=batch,target=target,split_sha256=digest(OUT/'split.json'),source_sha256=digest(__file__),lr=.05,momentum=.9,weight_decay=5e-4,eta_min=.001,workers=WORKERS,precision='float32',normalization=[.5,.5])
    if (folder/'config.json').exists() and json.loads((folder/'config.json').read_text())!=cfg: raise ValueError('Config changed; use a fresh run directory')
    save(folder/'config.json',cfg)
    save(folder/'environment.json',dict(python=platform.python_version(),torch=torch.__version__,device=DEVICE,gpu=torch.cuda.get_device_name() if DEVICE=='cuda' else None))
    net=model(exp).to(DEVICE)
    opt=torch.optim.SGD(net.parameters(),lr=.05,momentum=.9,weight_decay=5e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.001) if exp not in ['E0','E1'] else None
    start=0; best=(-1,float('-inf')); history=[]
    if (folder/'latest.pt').exists():
        state=torch.load(folder/'latest.pt',map_location='cpu',weights_only=False)
        net.load_state_dict(state['model']); opt.load_state_dict(state['optimizer'])
        if scheduler: scheduler.load_state_dict(state['scheduler'])
        start=state['epoch']+1; best=state['best']; history=state['history']
        random.setstate(state['random']); np.random.set_state(state['numpy']); torch.set_rng_state(state['torch'])
        if DEVICE=='cuda': torch.cuda.set_rng_state_all(state['cuda'])
    batches=loader('train',exp,target,batch=batch); validation=loader('val',batch=batch)
    for epoch in range(start,epochs):
        net.train(); begin=time.time(); total=correct=0; loss_sum=ce_sum=0.; lr=opt.param_groups[0]['lr']
        for x,y in batches:
            x,y=x.to(DEVICE),y.to(DEVICE); opt.zero_grad(set_to_none=True); z=net(x)
            ce=F.cross_entropy(z,y); loss=ce
            if not torch.isfinite(loss): raise FloatingPointError(f'{exp}: nonfinite loss')
            loss.backward(); opt.step(); total+=len(y); correct+=(z.argmax(1)==y).sum().item(); loss_sum+=loss.item()*len(y); ce_sum+=ce.item()*len(y)
        z,y=predict(net,validation); val_loss=F.cross_entropy(z,y).item(); acc=(z.argmax(1)==y).float().mean().item()
        row=dict(epoch=epoch+1,train_loss=loss_sum/total,train_ce=ce_sum/total,train_accuracy=correct/total,val_loss=val_loss,val_accuracy=acc,lr=lr,seconds=time.time()-begin)
        history.append(row)
        if (acc,-val_loss)>best:
            best=(acc,-val_loss); atomic_checkpoint(dict(model=net.state_dict(),epoch=epoch,config=cfg,validation_accuracy=acc,validation_loss=val_loss),folder/'best.pt')
        if scheduler: scheduler.step()
        state=dict(model=net.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict() if scheduler else None,epoch=epoch,best=best,history=history,random=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if DEVICE=='cuda' else [])
        atomic_checkpoint(state,folder/'latest.pt')
        with (folder/'history.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=row); writer.writeheader(); writer.writerows(history)
        print(exp,seed,row,flush=True)
    save(folder/'complete.json',dict(epochs=epochs,best_accuracy=best[0],best_loss=-best[1],checkpoint_sha256=digest(folder/'best.pt')))

def diagnose(seed):
    net=load_model('E3',seed); scores={}
    z,y=predict(net,loader('val')); clean=(z.argmax(1)==y).float().mean().item()
    for kind in KINDS:
        values=[]
        for level in range(3):
            z,y=predict(net,loader('val',corruption=(kind,level))); values.append((z.argmax(1)==y).float().mean().item())
        scores[kind]=values
    save(OUT/f'diagnosis_{seed}.json',dict(clean_accuracy=clean,scores=scores,mean_drop={k:clean-float(np.mean(v)) for k,v in scores.items()},target=min(KINDS,key=lambda k:np.mean(scores[k])),checkpoint_sha256=digest(OUT/f'E3_{seed}'/'best.pt')))

def metrics(z,y,temp=1):
    p=F.softmax(z/temp,1); confidence,pred=p.max(1); ok=pred==y; cm=torch.bincount(y*10+pred,minlength=100).reshape(10,10)
    bins=[]; ece=0.
    for i in range(15):
        mask=(confidence>=i/15)&(confidence<(i+1)/15 if i<14 else confidence<=1)
        n=mask.sum().item(); accuracy=ok[mask].float().mean().item() if n else 0.; conf=confidence[mask].mean().item() if n else 0.
        ece+=n/len(y)*abs(accuracy-conf); bins.append([n,accuracy,conf])
    errors=((confidence>=.9)&~ok).sum().item()
    return dict(accuracy=ok.float().mean().item(),nll=F.cross_entropy(z/temp,y).item(),brier=((p-F.one_hot(y,10))**2).sum(1).mean().item(),ece=ece,high_confidence_errors=errors,high_confidence_error_fraction=errors/len(y),confusion=cm.tolist(),per_class=(cm.diag()/cm.sum(1)).tolist(),bins=bins)

def fit_temperature(zc,yc):
    logt=torch.zeros((),requires_grad=True); opt=torch.optim.LBFGS([logt],max_iter=50,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad(); loss=F.cross_entropy(zc/logt.clamp(-5,5).exp(),yc); loss.backward(); return loss
    opt.step(closure); temp=logt.detach().clamp(-5,5).exp().item()
    if F.cross_entropy(zc/temp,yc)>F.cross_entropy(zc,yc): return 1.
    return temp

def evaluate(exp,seed):
    if not (OUT/'frozen.json').exists(): raise RuntimeError('Finish suite and freeze before test access')
    folder=OUT/f'{exp}_{seed}'
    frozen=json.loads((OUT/'frozen.json').read_text())
    if digest(folder/'best.pt')!=frozen['checkpoints'][f'{exp}_{seed}']: raise RuntimeError('Checkpoint changed after freeze')
    net=load_model(exp,seed)
    zc,yc=predict(net,loader('cal')); temp=fit_temperature(zc,yc)
    np.savez_compressed(folder/'calibration_predictions.npz',logits=zc.numpy(),labels=yc.numpy())
    thresholds={str(t):torch.quantile(F.softmax(zc/t,1).max(1).values,.05).item() for t in [1,temp]}
    results={'temperature':temp,'thresholds':thresholds,'conditions':{},'checkpoint_sha256':digest(folder/'best.pt'),'split_sha256':digest(OUT/'split.json')}
    for corruption in [None]+[(k,l) for k in KINDS+['jpeg'] for l in range(3)]:
        name='clean' if corruption is None else f'{corruption[0]}_{corruption[1]+1}'
        cache=folder/f'{name}_predictions.npz'
        if cache.exists():
            cached=np.load(cache); z=torch.from_numpy(cached['logits']); y=torch.from_numpy(cached['labels'])
        else:
            z,y=predict(net,loader('test',corruption=corruption)); np.savez_compressed(cache,logits=z.numpy(),labels=y.numpy())
        assert torch.equal(z.argmax(1),(z/temp).argmax(1))
        raw=metrics(z,y); calibrated=metrics(z,y,temp)
        for t,m in [(1,raw),(temp,calibrated)]:
            confidence,pred=F.softmax(z/t,1).max(1); accepted=confidence>=thresholds[str(t)]
            m['coverage']=accepted.float().mean().item(); m['accepted_error']=float((pred[accepted]!=y[accepted]).float().mean()) if accepted.any() else None
        results['conditions'][name]=dict(raw=raw,calibrated=calibrated)
    save(folder/'evaluation.json',results)

def suite(batch=128):
    if not (OUT/'frozen.json').exists():
        for exp,seed in RUNS:
            save(OUT/'progress.json',dict(stage='training',experiment=exp,seed=seed,time=time.time()))
            if exp=='R1': diagnose(seed)
            train(exp,seed,batch=batch)
        save(OUT/'frozen.json',dict(time=time.time(),note='All training complete; no test-driven tuning',checkpoints={f'{e}_{s}':digest(OUT/f'{e}_{s}'/'best.pt') for e,s in RUNS}))
    for exp,seed in RUNS:
        save(OUT/'progress.json',dict(stage='evaluation',experiment=exp,seed=seed,time=time.time()))
        if not (OUT/f'{exp}_{seed}'/'evaluation.json').exists(): evaluate(exp,seed)
    save(OUT/'progress.json',dict(stage='evaluated',time=time.time()))

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('command',choices=['prepare','train','diagnose','evaluate','suite']); parser.add_argument('--experiment',default='E2',choices=EXPERIMENTS); parser.add_argument('--seed',type=int,default=42); parser.add_argument('--epochs',type=int,default=100); parser.add_argument('--batch',type=int,default=128); parser.add_argument('--smoke',action='store_true'); args=parser.parse_args()
    if args.command=='prepare': prepare()
    elif args.command=='train': train(args.experiment,args.seed,args.epochs,args.smoke,args.batch)
    elif args.command=='diagnose': diagnose(args.seed)
    elif args.command=='evaluate': evaluate(args.experiment,args.seed)
    else: suite(args.batch)
