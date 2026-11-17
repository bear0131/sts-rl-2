import torch
import torch.nn.functional as F
from .calibrated_linear import FrozenLinear
from .calibrated_attention import attention


def install(directory, side):
    global owner, ff, base_transformer
    owner = FrozenLinear(directory, side)
    ff = {a: FrozenLinear(directory, side, activation=a) for a in (1, 2, 3)}
    base_transformer = torch._transformer_encoder_layer_fwd
    torch.nn.functional.linear = owner
    torch._transformer_encoder_layer_fwd = transformer


def close():
    torch._transformer_encoder_layer_fwd = base_transformer
    torch.nn.functional.linear = owner.native
    for plan in (owner, *ff.values()):
        plan.close()


def transformer(
    x,
    dim,
    h,
    qw,
    qb,
    pw,
    pb,
    gelu,
    norm_first,
    eps,
    nw,
    nb,
    nw2,
    nb2,
    fw,
    fb,
    ow,
    ob,
    mask=None,
    mt=None,
):
    if x.is_nested or x.ndim != 3 or (mask is not None and mt != 1):
        return base_transformer(
            x,
            dim,
            h,
            qw,
            qb,
            pw,
            pb,
            gelu,
            norm_first,
            eps,
            nw,
            nb,
            nw2,
            nb2,
            fw,
            fb,
            ow,
            ob,
            mask,
            mt,
        )

    def norm(t, w, b):
        return F.layer_norm(t, (dim,), w, b, eps)

    first = norm(x, nw, nb) if norm_first else x
    res = x + attention(first, dim, h, qw, qb, pw, pb, mask, mt)
    if not norm_first:
        res = norm(res, nw, nb)
    inp = norm(res, nw2, nb2) if norm_first else res
    inner = ff[1 if gelu else 2](inp.reshape(-1, dim), fw, fb)
    outer = ff[3](inner, ow, ob).view_as(x)
    y = res + outer
    return y if norm_first else norm(y, nw2, nb2)
