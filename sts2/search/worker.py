"""The only CUDA-owning process. Importing this module is CPU safe."""


def run_worker(commands, responses, settings, replay=None):
    from pathlib import Path
    import os, sys, time, queue, pickle, traceback, collections, subprocess, json, hashlib, importlib.util
    import numpy as np
    import torch
    from sts2.decision.temperature import upper_policy_logits

    P = Path(__file__).resolve().parent
    engine = arena = upper = scorer = None
    cancelled = []
    counts = collections.Counter()
    before = None
    policy = None
    loaded_modules = {}

    def emit(kind, value, ident=None):
        responses.put((kind, ident, value), timeout=120)

    def abort(reason):
        nonlocal cancelled
        if scorer is not None:
            scorer.close()
        if engine is None or engine.closed:
            return
        engine.graph_scorer.close()
        cancelled = [
            dict(key=h.key, slot=h.slot, generation=h.generation, reason=reason)
            for h in engine.ledger.pending.values()
        ]
        engine.launch(
            "stream_destroy",
            [engine.arena, engine.constructed],
            [engine.n],
            grid=engine.n,
        )
        engine.launch(
            "stream_destroy",
            [engine.roots, engine.root_constructed],
            [engine.m],
            grid=engine.m,
        )
        torch.cuda.synchronize()
        engine.state_pages.release(list(engine.page_leases.values()))
        engine.page_leases.clear()
        engine.state_pages.close()
        engine.closed = True
        engine.modules.references -= 1
        if hasattr(engine, "ragged_buffers"):
            engine.ragged_buffers.clear()

    def stats():
        if settings.get("split_id") is not None:
            where = Path(os.environ["STS_FULL480_RUN_DIR"]).parent
            owners = [(0, live_setup.owner), *live_setup.ff.items()]
            (where / f"worker-plan-{os.getpid()}.json").write_text(
                json.dumps({str(i): dict(o.counts) for i, o in owners})
            )
            if live_setup.owner.missing_shapes is not None:
                (where / f"linear-misses-{os.getpid()}.json").write_text(json.dumps({
                    "format": "sts2.linear-plan-misses/1",
                    "side": settings["split_id"],
                    "activations": {str(i): o.missing_plan_rows() for i, o in owners},
                }))
        return dict(
            pid=os.getpid(),
            parent_pid=settings["parent_pid"],
            counts=dict(counts),
            cancelled=cancelled,
            worker_path=str(Path(__file__).resolve()),
            loaded_modules=loaded_modules,
            full_model_digest=before,
            weights_unchanged=policy is not None
            and state_digest(policy.state_dict()) == before,
            fallback_graph={} if scorer is None else scorer.statistics(),
            upper_graph={} if upper is None else upper.statistics(),
            pool={}
            if engine is None
            else dict(
                pending=len(engine.ledger),
                active=engine.active_count,
                graph=engine.graph_scorer.statistics(),
                counts=dict(engine.completed_counts),
                ragged_counts=dict(getattr(engine, "ragged_counts", {})),
                real_neural_rows=engine.real_neural_rows,
                forced_skips=engine.skipped_forced_rows,
                model_calls=engine.model_calls,
                iterations=engine.iterations,
                state_pages=engine.state_pages.statistics(),
                modules_closed=engine.modules.closed,
                identity=engine.modules.identity,
                capacity=engine.m,
                frame=engine.frame_cap,
                tile=engine.tile,
            ),
            torch_allocated=torch.cuda.memory_allocated(),
            torch_reserved=torch.cuda.memory_reserved(),
            torch_peak=torch.cuda.max_memory_allocated(),
            cpu_self_seconds=time.process_time(),
        )

    try:
        if settings.get("split_id") is not None:
            os.environ["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = "60"
            side = settings["split_id"]
            registry = Path(settings["registry"])
            temporary = registry / f"{side}.tmp"
            temporary.write_text(str(os.getpid()))
            temporary.replace(registry / f"{side}.pid")
            for _ in range(200):
                if (registry / f"{1 - side}.pid").is_file():
                    break
                time.sleep(0.05)
            owned = {int((registry / f"{i}.pid").read_text()) for i in range(2)} | {
                int(os.environ["STS_FULL480_MPS_SERVER_PID"]),
                settings["parent_pid"],
            }
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        import sts2.game  # Spawned Windows processes need the original native DLL bootstrap.
        from .combo_runtime import BattleArena, BattlePool
        from .combo_model import DeckWeights
        from .deck_inputs import DeckInputTables
        from .run_device import artifact_directory

        artifacts = artifact_directory()
        from .support import state_digest
        from .upper import UpperPolicyInference
        from . import support as ind

        if settings.get("split_id") is not None:
            from . import calibrated_transformer as live_setup

            live_setup.install(
                Path(os.environ["STS_FULL480_MPS_PLANS"]), settings["split_id"]
            )
        from sts2.policy import restore_policy

        core, _ = restore_policy(settings["policy_path"], optimizer=False)
        policy = torch.nn.Module()
        policy.core = core
        del _

        before = state_digest(policy.state_dict())
        assert before == settings["expected_digest"]
        policy = policy.cuda().eval()
        with torch.inference_mode():
            deck = (
                getattr(policy.core, "model_contract", None) == "deck-latent-combat-v1"
            )
            upper = UpperPolicyInference(policy.core, "cuda", worker_snapshot=True)
            upper.__enter__()
            flat = None
            if deck:
                flat = DeckWeights(policy.core)
                flat.input_tables = DeckInputTables(policy.core, settings["prototypes"])
                flat.inference = upper
            arena = BattleArena(settings["capacity"], deck=deck)
            engine = BattlePool(
                arena,
                settings["budget_cap"],
                search_slots=settings["search_slots"],
                net=policy.core.combat if deck else policy.small_playout,
                flat=flat,
                frame=settings["frame"],
                tile=settings["tile"],
                step_batch=8 if settings.get("split_id") is not None else 4,
            )
            assert engine.modules.identity["rules"]["abi_layout"] == engine.modules.identity["observer"]["abi_layout"]
            assert engine.graph_scorer.statistics()["chain_step_version"] == engine.modules.identity["rules"]["chain_step_version"]
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            pids = [
                int(x)
                for x in subprocess.check_output(
                    ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                    text=True,
                ).split()
            ]
            expected_pids = (
                {os.getpid(), settings["parent_pid"]}
                if settings["parent_cuda"]
                else {os.getpid()}
            )
            # WDDM includes desktop graphics in compute-apps; it cannot certify exclusive CUDA use.
            shared_pids = set(settings.get("shared_gpu_pids", ()))
            if settings.get("split_id") is not None:
                assert os.getpid() in pids and set(pids) <= owned | shared_pids, pids
                visible_sms = torch.cuda.get_device_properties(0).multi_processor_count
                print("C49_WORKER_SMS", settings["split_id"], visible_sms, flush=True)
                assert 100 <= visible_sms <= 104, visible_sms
            else:
                expected_pids.update(shared_pids)
                server_pid = os.environ.get("STS_FULL480_MPS_SERVER_PID")
                if server_pid:
                    expected_pids.add(int(server_pid))
                assert (
                    expected_pids <= set(pids)
                    if os.name == "nt"
                    else set(pids) == expected_pids
                ), pids
            startup = stats()
            startup["gpu_pids"] = pids
            startup["gpu_exclusive_verified"] = os.name != "nt" and not shared_pids
            emit("ready", startup)
            submissions = {}
            submission_sources = set()

            def flush_submissions():
                if not submissions:
                    return
                started = time.perf_counter()
                engine.submit(submissions)
                if replay is not None:
                    replay.submitted(submissions)
                counts["seconds_submit"] += time.perf_counter() - started
                counts["submit_calls"] += 1
                counts["submit_roots"] += len(submissions)
                counts["submit_max_roots"] = max(
                    counts["submit_max_roots"], len(submissions)
                )
                submissions.clear()
                submission_sources.clear()

            stop = False
            loop_started = time.perf_counter()
            while not stop:
                advanced = False
                if replay is not None:
                    packets = iter(replay.batch())
                    packet = next(packets, None)
                elif not engine.pending:
                    packet = commands.get()
                else:
                    try:
                        packet = commands.get_nowait()
                    except queue.Empty:
                        packet = None
                for index in range(64):
                    if packet is None:
                        break
                    kind, payload, ident = pickle.loads(packet)
                    answer = None
                    # Within the original 64-command batch, independent arena steps cannot
                    # change these root snapshots. Flush before touching a source or replying.
                    if submissions and (
                        kind not in ("submit", "step")
                        or ident is not None
                        or (
                            kind == "step"
                            and not submission_sources.isdisjoint(payload)
                        )
                    ):
                        flush_submissions()
                    if replay is not None:
                        required = replay.dependencies(kind, payload)
                        if required.intersection(submissions):
                            flush_submissions()
                        while required.intersection(replay.pending):
                            ready = engine.receive(steps=1)
                            if ready:
                                emit("roots", ready)
                    start = time.perf_counter()
                    if kind == "initial_context":
                        from .initial_joint_encoder import seed

                        seed(upper, payload)
                    elif kind == "load":
                        rows, expected = payload
                        answer = arena.load(rows)
                        assert answer == expected
                    elif kind == "step":
                        arena.step(payload)
                    elif kind == "drop":
                        arena.drop(payload)
                    elif kind == "snapshot":
                        answer = arena.snapshot(payload)
                    elif kind == "keys":
                        answer = arena.keys(payload)
                    elif kind == "submit":
                        assert submissions.keys().isdisjoint(payload), (
                            "duplicate queued root"
                        )
                        submissions.update(payload)
                        submission_sources.update(
                            row["mirror"][0]
                            for row in payload.values()
                            if "mirror" in row
                        )
                    elif kind == "reference":
                        assert not engine.pending
                        engine.submit(payload)
                        answer = {}
                        while engine.pending:
                            answer.update(engine.receive())
                    elif kind == "tick_only" and replay is not None:
                        if engine.active_count and not advanced:
                            finish = engine.frame_pipeline.tick(
                                deferred=True, steps=engine.step_batch
                            )
                            finish()
                            advanced = True
                    elif kind in ("upper", "upper_reference"):
                        finish_step = None
                        if (
                            kind == "upper"
                            and deck
                            and engine.active_count
                            and not advanced
                        ):
                            finish_step = engine.frame_pipeline.tick(
                                deferred=True, steps=engine.step_batch
                            )
                            advanced = True
                            counts["upper_overlap_ticks"] += 1
                        try:
                            inference_stream = (
                                engine.frame_pipeline.inference_stream
                                if finish_step is not None
                                else torch.cuda.current_stream()
                            )
                            with torch.cuda.stream(inference_stream):
                                if len(payload) == 2:
                                    obs, masks = payload
                                    temperature = 1.0
                                else:
                                    obs, masks, temperature = payload
                                if kind == "upper" and deck:
                                    logits, values, context = upper(
                                        obs, with_search_context=True
                                    )
                                elif kind == "upper":
                                    logits, values = upper(obs)
                                else:
                                    from .support import observation_as_tensor

                                    logits, values = policy.core.actor_critic(
                                        observation_as_tensor(obs, "cuda")
                                    )
                                from types import SimpleNamespace

                                legal = torch.as_tensor(
                                    masks, dtype=torch.bool, device=logits.device
                                )
                                if not legal.any(-1).all():
                                    raise ValueError("empty policy action mask")
                                raw = torch.distributions.Categorical(
                                    logits=upper_policy_logits(logits.float(), obs["phase"], legal, temperature)
                                )
                                masked = torch.distributions.Categorical(
                                    logits=raw.logits.masked_fill(~legal, -1e8)
                                )
                                dist = SimpleNamespace(distribution=masked)
                                answer = dict(
                                    probabilities=dist.distribution.probs.cpu().numpy(),
                                    logprobs=dist.distribution.logits.cpu().numpy(),
                                    values=values.float().flatten().cpu().numpy(),
                                    reward=ind.reward_monitor.policy_probabilities(
                                        dist, obs
                                    ),
                                    campfire=ind.campfire_monitor.policy_probabilities(
                                        dist, obs
                                    ),
                                )
                                if deck:
                                    if kind == "upper_reference":
                                        projected = upper.search_context(obs)
                                        context = (
                                            projected.combat.cpu().numpy(),
                                            projected.anchor.cpu().numpy(),
                                        )
                                    answer.update(
                                        logits=logits.float().cpu().numpy(),
                                        context=context,
                                    )
                        finally:
                            if finish_step is not None:
                                finish_step()
                    elif kind == "statistics":
                        answer = stats()
                    elif kind == "upper_statistics":
                        answer = upper.statistics()
                    elif kind == "delay":
                        time.sleep(min(float(payload), 0.1))
                    elif kind == "flush":
                        answer = dict(
                            pending=len(engine.ledger), active=engine.active_count
                        )
                    elif kind == "close":
                        assert not engine.pending
                        stop = True
                    elif kind == "cancel":
                        abort(str(payload))
                        stop = True
                    else:
                        raise ValueError("unknown GPU command " + kind)
                    counts["commands_" + kind] += 1
                    counts["seconds_" + kind] += time.perf_counter() - start
                    if ident is not None:
                        flush_submissions()
                        emit("reply", answer, ident)
                    if stop or index == 63:
                        break
                    if replay is not None:
                        packet = next(packets, None)
                    else:
                        try:
                            packet = commands.get_nowait()
                        except queue.Empty:
                            packet = None
                flush_submissions()
                if not stop and engine.pending:
                    active_before = engine.active_count
                    start = time.perf_counter()
                    ready = engine.receive(steps=0 if advanced else 1)
                    elapsed = time.perf_counter() - start
                    counts["gpu_service_seconds"] += elapsed
                    counts["active_tick_time_sum"] += active_before * elapsed
                    counts["active_tick_sum"] += active_before
                    counts["ticks"] += 1
                    if ready:
                        emit("roots", ready)
                        counts["roots_published"] += len(ready)
            counts["loop_wall_seconds"] = time.perf_counter() - loop_started
            shutdown_started = time.perf_counter()
            if scorer is not None:
                scorer.close()
            if not engine.closed:
                engine.close()
            arena.close()
            upper.__exit__(None, None, None)
            torch.cuda.synchronize()
            counts["shutdown_seconds"] = time.perf_counter() - shutdown_started
            final = stats()
            assert final["weights_unchanged"]
            if settings.get("split_id") is not None:
                live_setup.close()
            emit("closed", final)
    except BaseException:
        failure = traceback.format_exc()
        try:
            with torch.inference_mode():
                abort("worker exception")
                if arena is not None and not arena.closed:
                    arena.close()
                if upper is not None:
                    upper.__exit__(None, None, None)
        except BaseException:
            failure += "\nCleanup failure:\n" + traceback.format_exc()
        emit("error", failure)
        emit("closed", dict(error=failure, cancelled=cancelled, pid=os.getpid()))
