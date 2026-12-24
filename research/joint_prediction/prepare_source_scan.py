"""Make a disposable source-removal experiment on top of the pinned step scan."""
from pathlib import Path
import sys
from prepare_step_scan import TRAINER, build as build_step, patch as patch_step


def patch(src):
    code=patch_step(src)
    old="    from .step_scan import StepScan\n"
    new="    from .source_scan import SourceScan as StepScan\n"
    guard="                m_gpu = _scan_metrics\n                _scan.finish()\n                continue"
    guard2="                m_gpu = _scan_metrics\n                if not _scan.virtual:\n                    _scan.finish()\n                    continue"
    if code.count(old)!=1 or code.count(guard)!=1:
        raise RuntimeError("Probe revision drift")
    result=code.replace(old,new).replace(guard,guard2)
    compile(result,TRAINER,"exec")
    return result


def build(src,dst):
    code=patch((src/TRAINER).read_bytes().decode())
    mod=Path(__file__).with_name("source_scan.py").read_bytes()
    compile(mod,"source_scan.py","exec")
    build_step(src,dst)
    (dst/TRAINER).write_bytes(code.encode())
    with (dst/"sts2/v2/source_scan.py").open("xb") as f:
        f.write(mod)


if __name__=="__main__":
    build(Path(sys.argv[1]),Path(sys.argv[2]))
