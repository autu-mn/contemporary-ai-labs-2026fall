"""Core experiment checks; no dataset download required."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import experiment as e


class ProtocolTests(unittest.TestCase):
    def test_metrics_manual(self):
        z=torch.full((4,10),-100.)
        for i,c in enumerate([0,0,1,2]): z[i,c]=100
        m=e.metrics(z,torch.tensor([0,1,1,2]))
        self.assertEqual(m['accuracy'],.75)
        self.assertAlmostEqual(m['ece'],.25)
        self.assertAlmostEqual(m['brier'],.5)
        self.assertEqual(m['confusion'][1][0],1)
        self.assertEqual(sum(map(sum,m['confusion'])),4)

    def test_calibration_improves_nll_and_keeps_labels(self):
        z=torch.zeros(100,10); z[:,0]=8
        y=torch.tensor([0]*60+[1]*40)
        t=e.fit_temperature(z,y)
        self.assertTrue(np.isfinite(t) and t>0)
        self.assertTrue(torch.equal(z.argmax(1),(z/t).argmax(1)))
        self.assertLessEqual(e.metrics(z,y,t)['nll'],e.metrics(z,y)['nll'])

    def test_corruptions(self):
        x=torch.linspace(0,1,3*32*32).reshape(3,32,32)
        for kind in e.KINDS+['jpeg']:
            for severity in range(3):
                a=e.perturb(x,kind,severity,torch.Generator().manual_seed(7))
                b=e.perturb(x,kind,severity,torch.Generator().manual_seed(7))
                self.assertTrue(torch.equal(a,b)); self.assertEqual(a.shape,x.shape)
                self.assertGreaterEqual(a.min().item(),0); self.assertLessEqual(a.max().item(),1)

    def test_models(self):
        for exp in ['E2','E3']:
            net=e.model(exp); z=net(torch.randn(2,3,32,32)); self.assertEqual(z.shape,(2,10))
            z.sum().backward(); self.assertTrue(any(p.grad is not None for p in net.parameters()))

    def test_resume_matches_uninterrupted(self):
        data=TensorDataset(torch.arange(80,dtype=torch.float32).reshape(20,4)/80,torch.arange(20)%10)
        def batches(split,*args,**kwargs): return DataLoader(data,batch_size=5,shuffle=split=='train')
        def tiny(exp): return nn.Sequential(nn.Linear(4,16),nn.ReLU(),nn.Dropout(.3),nn.Linear(16,10))
        with tempfile.TemporaryDirectory() as temp:
            full=Path(temp)/'full'; resumed=Path(temp)/'resumed'
            for root in [full,resumed]: e.save(root/'split.json',{'train':[]})
            with patch.object(e,'DEVICE','cpu'),patch.object(e,'loader',batches),patch.object(e,'model',tiny):
                with patch.object(e,'OUT',full): e.train('E2',epochs=2,batch=5)
                real=e.atomic_checkpoint
                def interrupt(state,path):
                    real(state,path)
                    if path.name=='latest.pt': raise InterruptedError('Simulated interruption after saved epoch')
                with patch.object(e,'OUT',resumed):
                    with patch.object(e,'atomic_checkpoint',interrupt),self.assertRaises(InterruptedError): e.train('E2',epochs=2,batch=5)
                    e.train('E2',epochs=2,batch=5)
                a=torch.load(full/'E2_42/latest.pt',weights_only=False)
                b=torch.load(resumed/'E2_42/latest.pt',weights_only=False)
                for key in a['model']: self.assertTrue(torch.equal(a['model'][key],b['model'][key]),key)
                self.assertEqual(a['history'][-1]['val_loss'],b['history'][-1]['val_loss'])

    def test_real_split_when_available(self):
        path=e.OUT/'split.json'
        if not path.exists(): self.skipTest('Data not present on this host')
        parts=json.loads(path.read_text())
        self.assertEqual([len(parts[k]) for k in ['train','val','cal']],[45000,2500,2500])
        combined=sum(parts.values(),[])
        self.assertEqual(len(set(combined)),50000)
        try:
            labels=np.array(e.datasets.CIFAR10(e.ROOT/'data',train=True).targets)
        except RuntimeError:
            self.skipTest('Split artifact is present, but raw CIFAR-10 is not stored on this host')
        for key,n in [('train',4500),('val',250),('cal',250)]:
            np.testing.assert_array_equal(np.bincount(labels[parts[key]],minlength=10),np.full(10,n))


if __name__=='__main__': unittest.main()
