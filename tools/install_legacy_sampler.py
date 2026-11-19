"""Install the shared slot scheduler into a prepared full480 legacy runtime."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile


search_package = Path(__file__).resolve().parents[1] / "sts2" / "search"


def replace(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"unexpected legacy source at {before[:80]!r}")
    return source.replace(before, after)


def sampler_files(reference):
    """Only connect the legacy module names and arguments to the shared scheduler."""
    files = {name: (search_package / name).read_text(encoding="utf8")
             for name in ("dispatch.py", "split_service.py")}
    files["service.py"] = "from .service_devicestepfull480141 import ArenaProxy, GpuService\n"
    encoder = (search_package / "initial_joint_encoder.py").read_text(encoding="utf8")
    files["initial_joint_encoder.py"] = replace(encoder, "from .upper import UpperPolicyInference",
                                               "from rl.search.rollout_inference import UpperPolicyInference")
    name = "service_devicestepfull480141.py"
    source = (reference / name).read_text(encoding="utf8")
    source = replace(source, "from .worker_devicestepfull480141 import run_worker",
                     "from .worker_devicestepfull480141 import run_worker\nfrom .dispatch import RootQueue, search_slots")
    source = replace(source, "self.outstanding=set();",
                     "self.root_queue=RootQueue(search_slots(capacity,calibrated=split_id is not None));self.outstanding=self.root_queue.outstanding;")
    source = replace(source, "registry=registry,capacity=capacity,policy_path=",
                     "registry=registry,capacity=capacity,search_slots=self.root_queue.capacity,policy_path=")
    source = replace(source, "if rows:self.send('submit',rows);self.outstanding.update(rows)",
                     "self.root_queue.submit(rows,self.send)")
    files[name] = replace(source, "self.outstanding.difference_update(out);return out",
                          "self.root_queue.complete(out,self.send);return out")

    name = "full_seeded.py"
    source = (reference / name).read_text(encoding="utf8")
    start = source.index("  service_type = GpuService")
    end = source.index("  worker_policy=", start)
    source = source[:start] + (
        "  from .split_service import search_service_type\n"
        "  service_type=search_service_type(len(batch.envs)) if batch.pair.get('collect_ppo') else GpuService\n"
    ) + source[end:]
    files[name] = replace(source, "frame=batch.pair.get('cuda_wave_capacity',65536),",
                          "frame=min(32768,batch.pair.get('cuda_wave_capacity',65536)) if service_type is not GpuService else batch.pair.get('cuda_wave_capacity',65536),")

    name = "flex_runtime.py"
    source = (reference / name).read_text(encoding="utf8")
    source = replace(source, "def __init__(self,mirror,budget_cap=1000,**kw):",
                     "def __init__(self,mirror,budget_cap=1000,*,search_slots=None,**kw):")
    files[name] = replace(source, "  super().__init__(mirror.m,budget_cap,modules=mirror.modules,**kw)",
                          '  capacity=mirror.m if search_slots is None else search_slots\n'
                          '  if not 1<=capacity<=mirror.m:raise ValueError("invalid physical search slot count")\n'
                          '  super().__init__(capacity,budget_cap,modules=mirror.modules,**kw)')

    name = "worker_devicestepfull480141.py"
    source = (reference / name).read_text(encoding="utf8")
    source = replace(source, "engine=BattlePool(arena,settings['budget_cap'],net=",
                     "engine=BattlePool(arena,settings['budget_cap'],search_slots=settings['search_slots'],net=")
    files[name] = replace(source, "   else:assert (expected_pids<=set(pids)",
                          "   else:\n    if os.getenv('STS_FULL480_MPS_SERVER_PID'):expected_pids.add(int(os.environ['STS_FULL480_MPS_SERVER_PID']))\n    assert (expected_pids<=set(pids)")
    return files


def guarded_trainer(source):
    source = replace(source, "import argparse\n", "import argparse\nimport os\n")
    mark = "            rollout_sec = time.perf_counter() - started\n"
    return replace(source, mark, mark + """            sampling_limit = float(os.environ.get('STS_SAMPLING_LIMIT_SECONDS', 0))
            if sampling_limit:
                status = average_scalar_dict({'over_limit': float(rollout_sec > sampling_limit)}, ring_transport)
                over_count = round(status['over_limit'] * args.world_size)
                print('SAMPLING_LIMIT ' + json.dumps(dict(seconds=rollout_sec, limit=sampling_limit, over_count=over_count)), flush=True)
                if over_count:
                    raise RuntimeError(f'sampling time exceeded {sampling_limit:.3f}s on {over_count} ranks')
""")


def episode_return_reporting(callback, trainer):
    """Attach the existing VecMonitor terminal rewards to the distributed logger."""
    callback = replace(callback, "    def _on_training_start(self) -> None:",
        """    def _on_rollout_start(self) -> None:
        self._round_episode_reward = 0.
        self._round_natural_games = 0

    def _on_training_start(self) -> None:""")
    callback = replace(callback, "                self._pure_totals()['natural'] += 1",
        """                self._pure_totals()['natural'] += 1
                self._round_episode_reward += float(ep['r'])
                self._round_natural_games += 1""")
    callback = replace(callback, "            self.logger.record('pure_rl/censored_episodes_since_start', self._pure_censored)",
        """            self.logger.record('game/episode_return_sum', self._round_episode_reward)
            self.logger.record('game/episode_return_games', self._round_natural_games)
            self.logger.record('pure_rl/censored_episodes_since_start', self._pure_censored)""")
    trainer = replace(trainer, '_DISTRIBUTED_GAME_COUNT_KEYS = (',
        '_DISTRIBUTED_GAME_COUNT_KEYS = (\n    "game/episode_return_sum",\n    "game/episode_return_games",')
    return callback, trainer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="original calibrated full480 search directory")
    parser.add_argument("trainer", type=Path, help="original distributed_sb3.py")
    parser.add_argument("destination", type=Path, help="private runtime source directory")
    args = parser.parse_args()
    root = args.destination / "rl/search/full480"
    payload = {root / name: body for name, body in sampler_files(args.reference).items()}
    payload[args.destination / "rl/training/distributed_sb3.py"] = guarded_trainer(args.trainer.read_text(encoding="utf8"))
    for path, source in payload.items():
        compile(source, str(path), "exec")
        if path.is_symlink():
            raise ValueError(f"refusing to overwrite a shared source link: {path}")
        if not path.parent.is_dir():
            raise FileNotFoundError(path.parent)
    for path, source in payload.items():
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(source.encode("utf8"))
        try:
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
