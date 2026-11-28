"""Use the native scored-leaf result as the live teacher's only search feature source."""
import ctypes
import inspect
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import benchmark_sampling_without_forward as bench
from sts2.search import root_totals

site = Path(__file__).resolve().parent
ptr = ctypes.c_void_p
lib = ctypes.CDLL(str(site / "collector.so"))
lib.open_scored_collector.argtypes = [ctypes.POINTER(ptr),ctypes.c_int,ctypes.c_int,ptr,ptr,ptr]
lib.collect_scored.argtypes = [ptr,ptr,ptr,ctypes.c_ulonglong,ptr]
lib.close_scored_collector.argtypes = [ptr]

def check(code):
    if code:
        raise RuntimeError(f"native scored collector CUDA error {code}")

def trial(cp, gold, native, mode, chunks, labels):
    games = len(cp["games"])
    received = 0
    with ExitStack() as scope:
        if native:
            means = torch.empty((games,198),dtype=torch.float32,device="cuda")
            visits = torch.empty((games,198),dtype=torch.int32,device="cuda")
            rows = torch.empty((games,201),dtype=torch.int32,device="cuda")
            packed = np.zeros((games,201),np.int32)
            handle = ptr()
            stream = torch.cuda.current_stream().cuda_stream
            check(lib.open_scored_collector(ctypes.byref(handle),games,cp["signature"]["config"]["boss_budget"],
                                            means.data_ptr(),visits.data_ptr(),stream))
            scope.callback(lib.close_scored_collector,handle)
            def receive(values, offsets, buttons, budgets):
                nonlocal received
                caller = inspect.currentframe().f_back.f_locals
                slots = np.asarray(caller["slots"])
                step = caller["self"].steps-1
                packed[:,0] = -1
                packed[slots,0] = offsets
                packed[slots,1] = budgets
                counts = np.asarray([len(b) for b in buttons],np.int32)
                packed[slots,2] = counts
                for g,b in zip(slots,buttons,strict=True):
                    packed[g,3:3+len(b)] = b
                rows.copy_(torch.from_numpy(packed))
                assert values.is_contiguous() and values.dtype==torch.float32
                check(lib.collect_scored(handle,rows.data_ptr(),values.data_ptr(),step,torch.cuda.current_stream().cuda_stream))
                n = np.minimum(counts,budgets)
                owners = np.repeat(np.arange(len(slots)),n)
                ids = np.concatenate([b[:v] for b,v in zip(buttons,n,strict=True)])
                indices = slots[owners], ids
                received += sum(budgets)
                return owners, ids, visits.cpu().numpy()[indices], means.cpu().numpy()[indices]
            scope.enter_context(patch.object(root_totals,"action_means",receive))
        r = bench.run(cp,768,mode,chunks,labels,4,False)
    keys = ("hashes","ends","work","real_actions","optimizer_updates")
    observed = json.loads(json.dumps({k:r[k] for k in keys}))
    assert observed == {k:gold[k] for k in keys}
    if native:
        assert received == r["work"]["search_leaves"]
    return dict(native=native,mode=mode,seconds=r["sample_seconds"],wall=r["wall_seconds"],transfer=r["transfer_seconds"],
                received=int(received),fields=len(observed["hashes"]),roots=observed["work"]["search_roots"])

if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    cp=torch.load(sys.argv[1],map_location="cpu",weights_only=False)
    rank=int(cp["rank"])
    gold=json.loads((site/"gold.json").read_bytes())[rank]
    ab=[False,True] if rank==0 else [True,False]
    cases=[(v,"normal") for v in ab]+[(False,"record")]+[(v,"replay") for v in ab+ab[::-1]]
    results=[];chunks=[];labels=[]
    for native,mode in cases:
        x=trial(cp,gold,native,mode,chunks,labels)
        results.append(x)
        tmp=site/"result.tmp";tmp.write_text(json.dumps(dict(physical=rank,runs=results)));tmp.replace(site/"result.json")
        print(native,mode,round(x["seconds"],3),x["received"],flush=True)
