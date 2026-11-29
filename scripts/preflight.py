"""Real-data learning and checkpoint tests; uses training samples only."""
import time
from pathlib import Path
import torch
from torch.nn import functional as F
import experiment as e

def main():
    e.seed_all(42)
    ds=e.Data('train')
    # Draw examples across classes; split indices are stored class by class.
    items=[ds[c*4500+j] for c in range(10) for j in range(6)]
    x=torch.stack([v[0] for v in items]).to(e.DEVICE)
    y=torch.tensor([v[1] for v in items],device=e.DEVICE)
    net=e.model('E2').to(e.DEVICE)
    opt=torch.optim.Adam(net.parameters(),lr=.003)
    begin=time.time(); first=None
    for step in range(300):
        net.train(); opt.zero_grad(); z=net(x); loss=F.cross_entropy(z,y)
        if first is None: first=loss.item()
        loss.backward(); opt.step()
        if step%10==9:
            net.eval()
            with torch.no_grad(): accuracy=(net(x).argmax(1)==y).float().mean().item()
            if accuracy>=.98: break
    assert accuracy>=.95, f'Small-set learning failed: {accuracy}'
    net.eval()
    with torch.no_grad(): original=net(x)
    path=e.OUT/'smoke'/'overfit.pt'; path.parent.mkdir(parents=True,exist_ok=True)
    torch.save(net.state_dict(),path)
    reloaded=e.model('E2').to(e.DEVICE).eval()
    reloaded.load_state_dict(torch.load(path,map_location=e.DEVICE,weights_only=True))
    with torch.no_grad(): restored=reloaded(x)
    assert torch.equal(original,restored)
    result=dict(samples=len(y),steps=step+1,first_loss=first,last_train_loss=loss.item(),accuracy=accuracy,reload_identical=True,seconds=time.time()-begin)
    e.save(e.OUT/'preflight.json',result); print(result)

if __name__=='__main__': main()
