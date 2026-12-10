"""python -m pytest code/tests -q"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seq2seq.decoding import beam_search, greedy_decode  # noqa: E402
from seq2seq.metrics import bleu_scores, rouge_l  # noqa: E402
from seq2seq.models import CustomTransformer, RNNSeq2Seq, TorchTransformer  # noqa: E402
from seq2seq.tokenizer import BOS_ID, EOS_ID, PAD_ID  # noqa: E402

V = 100


def batch():
    src = torch.tensor([[5, 6, 7, 8, EOS_ID], [9, 10, EOS_ID, PAD_ID, PAD_ID]])
    tgt = torch.tensor([[BOS_ID, 11, 12, 13, EOS_ID], [BOS_ID, 14, EOS_ID, PAD_ID, PAD_ID]])
    return src, torch.tensor([5, 3]), tgt


def test_custom_matches_torch_parameter_layout():
    a, b = TorchTransformer(V), CustomTransformer(V)
    sa = sorted(p.numel() for p in a.parameters())
    sb = sorted(p.numel() for p in b.parameters())
    assert sa == sb


def copy_torch_to_custom(t: TorchTransformer, c: CustomTransformer):
    sd = {"embedding.weight": t.embedding.weight, "out_bias": t.out_bias,
          "enc_norm.weight": t.transformer.encoder.norm.weight, "enc_norm.bias": t.transformer.encoder.norm.bias,
          "dec_norm.weight": t.transformer.decoder.norm.weight, "dec_norm.bias": t.transformer.decoder.norm.bias}
    for i, L in enumerate(t.transformer.encoder.layers):
        p = f"enc_layers.{i}."
        sd.update({p + "self_attn.in_proj.weight": L.self_attn.in_proj_weight, p + "self_attn.in_proj.bias": L.self_attn.in_proj_bias,
                   p + "self_attn.out_proj.weight": L.self_attn.out_proj.weight, p + "self_attn.out_proj.bias": L.self_attn.out_proj.bias,
                   p + "ff.linear1.weight": L.linear1.weight, p + "ff.linear1.bias": L.linear1.bias,
                   p + "ff.linear2.weight": L.linear2.weight, p + "ff.linear2.bias": L.linear2.bias,
                   p + "norm1.weight": L.norm1.weight, p + "norm1.bias": L.norm1.bias,
                   p + "norm2.weight": L.norm2.weight, p + "norm2.bias": L.norm2.bias})
    for i, L in enumerate(t.transformer.decoder.layers):
        p = f"dec_layers.{i}."
        sd.update({p + "self_attn.in_proj.weight": L.self_attn.in_proj_weight, p + "self_attn.in_proj.bias": L.self_attn.in_proj_bias,
                   p + "self_attn.out_proj.weight": L.self_attn.out_proj.weight, p + "self_attn.out_proj.bias": L.self_attn.out_proj.bias,
                   p + "cross_attn.in_proj.weight": L.multihead_attn.in_proj_weight, p + "cross_attn.in_proj.bias": L.multihead_attn.in_proj_bias,
                   p + "cross_attn.out_proj.weight": L.multihead_attn.out_proj.weight, p + "cross_attn.out_proj.bias": L.multihead_attn.out_proj.bias,
                   p + "ff.linear1.weight": L.linear1.weight, p + "ff.linear1.bias": L.linear1.bias,
                   p + "ff.linear2.weight": L.linear2.weight, p + "ff.linear2.bias": L.linear2.bias,
                   p + "norm1.weight": L.norm1.weight, p + "norm1.bias": L.norm1.bias,
                   p + "norm2.weight": L.norm2.weight, p + "norm2.bias": L.norm2.bias,
                   p + "norm3.weight": L.norm3.weight, p + "norm3.bias": L.norm3.bias})
    c.load_state_dict({k: v.detach().clone() for k, v in sd.items()}, strict=True)


def test_custom_equals_torch_numerically():
    """拷贝相同权重后，自实现与 nn.Transformer 的输出应一致（验证 mask、缩放、残差与 LN 位置）。"""
    for norm_first in (False, True):
        torch.manual_seed(0)
        t, c = TorchTransformer(V, norm_first=norm_first).eval(), CustomTransformer(V, norm_first=norm_first).eval()
        copy_torch_to_custom(t, c)
        src, sl, tgt = batch()
        with torch.no_grad():
            a, b = t(src, sl, tgt[:, :-1]), c(src, sl, tgt[:, :-1])
        valid = tgt[:, :-1].ne(PAD_ID)
        assert torch.allclose(a[valid], b[valid], atol=1e-4), (a[valid] - b[valid]).abs().max()


def test_causal_mask_no_future_leak():
    torch.manual_seed(0)
    m = CustomTransformer(V).eval()
    src, sl, tgt = batch()
    with torch.no_grad():
        a = m(src, sl, tgt[:, :-1])
        tgt2 = tgt.clone()
        tgt2[0, 3] = 42
        b = m(src, sl, tgt2[:, :-1])
    assert torch.allclose(a[0, :3], b[0, :3], atol=1e-5)


def test_padding_does_not_change_output():
    torch.manual_seed(0)
    for m in (RNNSeq2Seq(V, 32, 16, 32, attention="bahdanau"), RNNSeq2Seq(V, 32, 16, 32, cell="lstm", attention="luong"),
              CustomTransformer(V, 32, 4, 1, 1, 64)):
        m.eval()
        src, sl, tgt = batch()
        with torch.no_grad():
            full = m(src[1:2], sl[1:2], tgt[1:2, :2])
            short = m(src[1:2, :3], sl[1:2], tgt[1:2, :2])
        assert torch.allclose(full, short, atol=1e-5)


def test_step_matches_forward_and_beam_runs():
    torch.manual_seed(0)
    for m in (RNNSeq2Seq(V, 32, 16, 32, attention="none"), RNNSeq2Seq(V, 32, 16, 32, attention="bahdanau"),
              TorchTransformer(V, 32, 4, 1, 1, 64), CustomTransformer(V, 32, 4, 1, 1, 64, pos_type="rope")):
        m.eval()
        src, sl, tgt = batch()
        with torch.no_grad():
            full = m(src, sl, tgt[:, :-1])
            enc, st = m.start(src, sl)
            for t in range(3):
                lg, st, _ = m.step(enc, st, tgt[:, t])
                assert torch.allclose(lg, full[:, t], atol=1e-4)
            g = greedy_decode(m, src, sl, max_extra=5)
            b1 = beam_search(m, src, sl, beam=1, max_extra=5)
            b4 = beam_search(m, src, sl, beam=4, alpha=0.6, max_extra=5)
        assert g == b1 and len(b4) == 2


def test_metrics_sanity():
    refs = ["A cat is sitting on the mat.", "Someone plays a guitar."]
    assert abs(bleu_scores(refs, refs)["bleu4"] - 100) < 1e-6
    assert abs(rouge_l(refs, refs) - 100) < 1e-6
