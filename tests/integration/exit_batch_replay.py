"""Check whether teacher row order and unrelated exits affect replay on a real checkpoint."""
import inspect
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch
import benchmark_sampling_without_forward as bench
from sts2.decision.upper_tokens import UpperTokens


def arrival_order(size, block, within, device):
    row = torch.arange(size, device=device)
    if within:
        first = row - row % block
        last = torch.clamp(first + block, max=size) - 1
        return last - row % block
    # Interleave rows from opposite ends of the ready list, including a partial final block.
    return torch.where(row % 2 == 0, row // 2, size - 1 - row // 2)


def compatible_order(teacher, prefix, inputs, owners, block_size):
    # Keep each row position's resource lengths and refresh status. Rows from
    # different original blocks can trade positions when the two calls have
    # the same batch length, padded widths and number of refreshed rows.
    ids = inputs['relics'].long()
    fixed = teacher.exit_counters[ids]
    counters = torch.where(fixed >= 0, fixed, inputs['relic_counters'])
    relics = ((ids != 0) & (counters != 0)).sum(1)
    width = 3 + relics + (inputs['potions'] != 0).sum(1)
    changed = (teacher._source_key(inputs, prefix.fields) != prefix.source.index_select(0, owners)).any(1)
    characteristics = torch.stack((relics, width, changed), 1)
    n = len(owners)
    pad = (-n) % block_size
    block = torch.nn.functional.pad(characteristics, (0,0,0,pad)).reshape(-1, block_size, 3)
    row = torch.arange(n, device=owners.device)
    group = row // block_size
    lengths = torch.clamp(n - group * block_size, max=block_size)
    classes = torch.cat((lengths[:, None], block[:, :, :2].amax(1)[group],
                         block[:, :, 2].sum(1)[group, None], characteristics), 1)
    _, label = torch.unique(classes, dim=0, return_inverse=True)
    positions = label.argsort(stable=True)
    sorted_label = label[positions]
    first = torch.searchsorted(sorted_label, sorted_label)
    last = torch.searchsorted(sorted_label, sorted_label, right=True)-1
    inverse = torch.empty_like(row)
    inverse[positions] = positions[first + last - row]
    return inverse


def sample(checkpoint, mode):
    original = UpperTokens.exit_values_in_blocks
    counters = torch.zeros((2, 4), device='cuda', dtype=torch.int64)
    largest = torch.zeros(2, device='cuda', dtype=torch.float64)
    calls = rows = 0

    def reordered(teacher, prefix, inputs, owners, block_size):
        nonlocal calls, rows
        n = len(owners)
        calls += 1
        rows += n
        if mode in ('audit', 'compatible'):
            gold = original(teacher, prefix, inputs, owners, block_size)
        for which in ((0, 1) if mode == 'audit' else (1,)):
            order = (compatible_order(teacher, prefix, inputs, owners, block_size)
                     if mode == 'compatible' else arrival_order(n, block_size, which == 0, owners.device))
            inputs_ready = {k: v.index_select(0, order) for k, v in inputs.items()}
            values = original(teacher, prefix, inputs_ready, owners.index_select(0, order), block_size)
            restored = torch.empty_like(values).index_copy_(0, order, values)
            if mode == 'arrivals':
                return restored
            diff = (gold.view(torch.int32) != restored.view(torch.int32)).flatten()
            dest = torch.arange(n, device=owners.device)
            different_position = order != dest
            switched_blocks = order // block_size != dest // block_size
            counters[which].add_(torch.stack((diff.sum(), different_position.sum(), switched_blocks.sum(),
                                              (diff.index_select(0, order) & switched_blocks).sum())))
            largest[which] = torch.maximum(largest[which], (restored.double()-gold.double()).abs().max())
        return restored if mode == 'compatible' else gold

    with patch.object(UpperTokens, 'exit_values_in_blocks', reordered):
        result = bench.run(checkpoint, 768, 'normal', [], [], 4, False)
    assert rows > 0 and calls > 0
    keys = ('hashes', 'ends', 'work', 'real_actions', 'optimizer_updates')
    output = json.loads(json.dumps({k: result[k] for k in keys}))
    return dict(mode=mode, output=output, rows=rows, calls=calls, differences=counters.cpu().tolist(),
                max_abs=largest.cpu().tolist(), seconds=result['wall_seconds'])


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    site = Path(__file__).resolve().parent
    cp = torch.load(sys.argv[1], map_location='cpu', weights_only=False)
    rank = int(cp['rank'])
    assert cp['round']==885 and len(cp['games'])==256
    assert Path(inspect.getsourcefile(inspect.unwrap(bench.collect_tokens))).samefile(
        Path.cwd()/'sts2/learning/token_rollout.py')
    gold = json.loads((site/f'gold-{rank}.json').read_bytes())
    runs = []
    modes = ('compatible',) if sys.argv[2:] == ['--compatible'] else ('audit', 'arrivals', 'arrivals')
    for mode in modes:
        trial = sample(cp, mode)
        if mode == 'audit':
            assert trial['output'] == gold
        elif len(runs) == 2:
            assert trial['output'] == runs[1]['output'], 'new arrival order failed its own replay'
        trial['changed_fields'] = [k for k,v in gold['hashes'].items() if trial['output']['hashes'][k]!=v]
        runs.append(trial)
        tmp = site/'result.tmp'
        tmp.write_text(json.dumps(dict(rank=rank, runs=runs)))
        tmp.replace(site/'result.json')
        print(mode, trial['rows'], trial['differences'], trial['max_abs'], trial['changed_fields'], flush=True)
