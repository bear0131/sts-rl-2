"""Compare the deployed encoder and the direct resource reader on real winning/escape leaves."""
import ctypes
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from unittest.mock import patch
import torch

import benchmark_sampling_without_forward as bench
from sts2.search.device_buffers import ScoringPool
from sts2.search.run_device import check, lib, ptr

site=Path(__file__).resolve().parent

def run(cp,gold,mode,variant,chunks,labels,fn):
    rows=0
    differences=torch.zeros((),device="cuda",dtype=torch.int64)
    original=ScoringPool.launch
    def launched(pool,name,tensors,ints=(),wide=(),grid=None,**kwargs):
        nonlocal rows
        if name!="deck_anchor_inputs":
            return original(pool,name,tensors,ints,wide,grid,**kwargs)
        rows+=int(ints[0])
        if variant=="audit":
            expected=torch.empty_like(tensors[-1])
            original(pool,name,[*tensors[:-1],expected],ints,wide,grid,**kwargs)
        with patch.dict(pool.funcs,{name:fn}):
            original(pool,name,tensors,ints,wide,grid,**kwargs)
        if variant=="audit":
            differences.add_(torch.count_nonzero(expected.view(torch.int32)!=tensors[-1].view(torch.int32)))
    with ExitStack() as scope:
        if variant!="original":
            scope.enter_context(patch.object(ScoringPool,"launch",launched))
        r=bench.run(cp,768,mode,chunks,labels,4,False)
    keys=("hashes","work","ends","real_actions","optimizer_updates")
    observed=json.loads(json.dumps({k:r[k] for k in keys}))
    assert observed=={k:gold[k] for k in keys}
    if variant!="original":
        assert rows==r["work"]["search_exit"] and differences.item()==0,(rows,r["work"]["search_exit"],differences.item())
    return dict(variant=variant,mode=mode,seconds=r["sample_seconds"],wall=r["wall_seconds"],transfer=r["transfer_seconds"],
                checked_resource_rows=rows if variant=="audit" else 0,direct_rows=rows,fields=len(observed["hashes"]))

if __name__=="__main__":
    torch.set_num_threads(1); torch.set_float32_matmul_precision("highest")
    cp=torch.load(sys.argv[1],map_location="cpu",weights_only=False);rank=int(cp["rank"])
    gold=json.loads((site/"gold.json").read_bytes())[rank]
    torch.cuda.init();torch.zeros(1,device="cuda")
    module=ptr();fn=ptr()
    check(lib.cuModuleLoad(ctypes.byref(module),str(site/"observer.cubin").encode()),"load exit resources")
    try:
        check(lib.cuModuleGetFunction(ctypes.byref(fn),module,b"deck_anchor_inputs"),"lookup exit resources")
        chunks=[];labels=[];results=[]
        pair=["original","direct"] if rank==0 else ["direct","original"]
        cases=[("audit","normal")]+[(v,"normal") for v in pair]+[("original","record")]+[(v,"replay") for v in pair+pair[::-1]]
        for v,mode in cases:
            x=run(cp,gold,mode,v,chunks,labels,fn);results.append(x)
            tmp=site/"result.tmp";tmp.write_text(json.dumps(dict(physical=rank,runs=results)));tmp.replace(site/"result.json")
            print(v,mode,round(x["seconds"],3),x["direct_rows"],flush=True)
    finally:
        check(lib.cuModuleUnload(module),"unload exit resources")
