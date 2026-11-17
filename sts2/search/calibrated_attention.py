import torch
import torch.nn.functional as F


def attention(x, dim, h, qw, qb, pw, pb, mask, mt, trace=False):
    (b, t, d) = x.shape
    raw = F.linear(x, qw, None)
    (q, k, v) = torch.ops.aten._transform_bias_rescale_qkv.default(raw, qb, h)
    scores = torch.bmm(q.view(b * h, t, -1), k.view(b * h, t, -1).transpose(1, 2)).view(
        b, h, t, t
    )
    prob = (
        torch.softmax(scores, -1)
        if mask is None
        else torch.ops.aten._masked_softmax.default(scores, mask.bool(), -1, mt)
    )
    mix = torch.bmm(prob.view(b * h, t, t), v.view(b * h, t, -1)).view(b, h, t, -1)
    cat = mix.transpose(1, 2).contiguous().view(b, t, d)
    out = F.linear(cat, pw, pb)
    return (out, dict(raw=raw, prob=prob, cat=cat)) if trace else out
