"""Reproduce the campfire entropy observation, or verify the saved legal-action rows."""
import json
from pathlib import Path
import sys
import numpy as np

receipt = Path(__file__).with_suffix('.json')


def measure(panel):
    sys.path.insert(0, str(panel.resolve()))
    from runtime import torch, path_for, weight_receipt, Session, TokenAgent, device_obs
    from winrate_anchor_eval import agent_digest
    from sts2.game import action_space, game_actions
    from sts2.learning.token_rollout import sample_buttons

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    rest, smith = [action_space._CAMP + game_actions.CAMPFIRE_OPTIONS[a] for a in ('rest', 'smith')]
    parts, cases = [], []
    for rank in range(4):
        with np.load(panel / f'panel-932-{rank}.npz') as archive:
            meta = archive['meta']
            legal = archive['obs_combat_legal'].astype(bool)
            take = (archive['groups']=='rest') & (meta[:,6]==meta[:,7]) & legal[:,rest] & legal[:,smith]
            parts.append({k[4:]:archive[k][take] for k in archive.files if k.startswith('obs_')})
            cases.extend(meta[take][:,[0,1,3,6,7]].tolist())
    batch = device_obs({k:np.concatenate([part[k] for part in parts]) for k in parts[0]}, 'cuda')
    legal = batch['combat_legal'].bool()
    evidence = dict(rest=rest, smith=smith, cases=cases, models={})
    session = Session(None, split_targets=True)
    try:
        for num in (885, 'original1015', 940, 969):
            path = path_for(num)
            checkpoint = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
            agent = TokenAgent.from_checkpoint(session.env.observation_space, checkpoint).eval()
            digest = agent_digest(agent)
            assert digest == json.loads(weight_receipt(path).read_bytes())['weight_sha256']
            with torch.no_grad():scores = agent.cuda().teacher(batch)[0].float()
            scores.requires_grad_(True)
            lp = scores.log_softmax(1)
            entropy = -(lp.exp() * lp.masked_fill(~legal, 0.)).sum()
            gradient, = torch.autograd.grad(.016*entropy, scores)
            logp = lp.detach().cpu().numpy()
            # The training sampler multiplies a shared uniform by the final CDF value.
            _, weights = sample_buttons(logp, np.full(len(cases), .5))
            cdf = np.cumsum(weights, axis=1)
            width = (cdf[:,smith]-cdf[:,smith-1])/cdf[:,-1]
            rows = []
            for j in range(len(cases)):
                ids = torch.where(legal[j])[0].tolist()
                rows.append(dict(legal=ids, logp=logp[j,ids].tolist(), smith_weight=float(weights[j,smith]),
                                 smith_sample_interval=float(width[j]), bonus_gradient=float(gradient[j,smith])))
            evidence['models'][str(num)] = dict(weight_sha256=digest, rows=rows)
    finally:
        session.close()
    receipt.write_text(json.dumps(evidence,indent=1,allow_nan=False)+'\n',encoding='utf-8')


def verify():
    data = json.loads(receipt.read_bytes())
    cases, rest, smith = data['cases'], data['rest'], data['smith']
    assert len({(r,s) for r,s,_,_,_ in cases}) == len(cases)
    assert all(h == m and action == rest for _,_,action,h,m in cases)
    for n, model in data['models'].items():
        rows = model['rows']
        assert len(rows) == len(cases)
        for row in rows:
            ids = row['legal']; assert sorted(ids) == ids and rest in ids and smith in ids
            lp = np.asarray(row['logp']); p = np.exp(lp); i = ids.index(smith)
            assert np.isclose(p.sum(),1.) and np.isclose(row['smith_weight'],p[i],rtol=1e-9,atol=0)
            cdf = np.cumsum(p)
            assert row['smith_sample_interval'] == (cdf[i]-cdf[i-1])/cdf[-1]
            exact = .016*p[i]*(-lp[i]+np.dot(p,lp))
            # Entropy gradients use FP32 exponentials, including the subnormal range.
            assert abs(row['bonus_gradient']-exact) <= max(2e-43, 2e-4*abs(exact))
        weights = np.asarray([r['smith_weight'] for r in rows]); grads = [r['bonus_gradient'] for r in rows]
        print(n,len(rows),'p [min,median,max]',np.quantile(weights,[0,.5,1]),'median gradient',np.median(grads),
              'zero sampling intervals',sum(r['smith_sample_interval']==0 for r in rows))


def compare_exploration():
    """Fixed logits. The PPO derivative conditions on drawing smith with unit advantage."""
    import math
    import torch

    data = json.loads(receipt.read_bytes())
    temperatures = (1, 2, 20, 30)
    probabilities = {t: [] for t in temperatures}
    conditional_gradients = {t: [] for t in temperatures}
    mixture_probabilities, mixture_gradients, barrier_gradients = [], [], []
    for row in data['models']['940']['rows']:
        smith = row['legal'].index(data['smith'])
        logits = torch.tensor(row['logp'], dtype=torch.double, requires_grad=True)
        k = len(logits)

        def unit_advantage_gradient(log_probability):
            # At the sampling weights new/old = 1, inside the PPO clip interval.
            ratio = (log_probability - log_probability.detach()).exp()
            return float(torch.autograd.grad(ratio, logits, retain_graph=True)[0][smith])

        for t in temperatures:
            logp = (logits / t).log_softmax(0)[smith]
            p = float(logp.detach().exp())
            grad = unit_advantage_gradient(logp)
            assert math.isclose(grad, (1-p)/t, rel_tol=1e-12)
            probabilities[t].append(p)
            conditional_gradients[t].append(grad)

        lp = logits.log_softmax(0)
        raw = float(lp[smith].detach().exp())
        epsilon = .01
        mixed = (1-epsilon)*lp[smith].exp() + epsilon/k
        mu = float(mixed.detach())
        grad = unit_advantage_gradient(mixed.log())
        assert math.isclose(grad, (1-epsilon)*raw*(1-raw)/mu, rel_tol=1e-12)
        mixture_probabilities.append(mu)
        mixture_gradients.append(grad)

        # One-sided variant of a log barrier, with the same target for each legal action.
        threshold = math.log(.01/k)
        strength = .001
        bonus = -strength * torch.relu(threshold-lp).mean()
        push = float(torch.autograd.grad(bonus, logits)[0][smith])
        below = lp.detach() < threshold
        expected = strength/k*(int(below[smith]) - int(below.sum())*raw)
        assert math.isclose(push, expected, rel_tol=1e-12)
        barrier_gradients.append(push)

    for t in temperatures:
        print(f'T={t} mean p={np.mean(probabilities[t]):.7g} median p={np.median(probabilities[t]):.7g} '
              f'median conditional unit-advantage derivative={np.median(conditional_gradients[t]):.7g}')
    print('1% uniform mixture: mean p and median unit-advantage derivative',
          np.mean(mixture_probabilities),np.median(mixture_gradients))
    print('barrier derivative min/max',min(barrier_gradients),max(barrier_gradients))
    print('expected smith draws per 10,000 comparable opportunities, 5% at T=30',
          10000*(.95*np.mean(probabilities[1]) + .05*np.mean(probabilities[30])))


if __name__ == '__main__':
    if sys.argv[1:]==['--compare-exploration']:
        compare_exploration()
    else:
        if len(sys.argv)>1:measure(Path(sys.argv[1]))
        verify()
