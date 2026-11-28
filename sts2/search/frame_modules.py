from .run_device import artifact_directory, ptr, lib, check
from pathlib import Path
import ctypes, hashlib, json
import torch

P = artifact_directory()


class FrameModules:
    def __init__(self, layout, *, deck=False, schema=None):
        self.handles = []
        self.functions = {}
        self.branch_frame_selections = False
        self.closed = False
        self.identity = {}
        try:
            self.load(layout, deck, schema)
        except BaseException:
            self.close()
            raise

    def load(self, layout, deck, schema):
        from .artifacts import battle_layout, binary, schema_digest
        manifest = json.loads((P / "build.json").read_text())
        if layout != battle_layout(manifest):
            raise ValueError("observer and battle artifacts use different layouts")
        for kind, receipt, name, functions in [
            (
                "observer",
                "observer-compile-0-result.json",
                "observer-0.cubin",
                [
                    "frame_observe",
                    "frame_observe_special",
                    "normal_prepare",
                    "normal_features",
                    "frame_layout",
                    "observer_layout",
                    "packed_layout",
                ],
            ),
            (
                "builder",
                "builder-build.json",
                "token_builder.cubin",
                ["pack_short", "pack_medium", "pack_long", "packed_finalize"],
            ),
        ]:
            if not deck:
                raise ValueError("expected the round-501 consumer")
            if kind == "observer":
                if hashlib.sha256(schema.encode()).hexdigest() != schema_digest():
                    raise ValueError("policy schema mismatch")
                functions = functions + [
                    "deck_anchor_inputs",
                    "deck_context_misc",
                    "deck_fallback_features",
                ]
            binary_path, digest = binary(kind)
            h = ptr()
            check(
                lib.cuModuleLoad(ctypes.byref(h), str(binary_path).encode()),
                "load frame " + kind,
            )
            self.handles.append(h)
            self.identity[kind] = dict(sha256=digest)
            if kind == "observer":
                observer_handle = h
            for name in functions:
                f = ptr()
                check(lib.cuModuleGetFunction(ctypes.byref(f), h, name.encode()), name)
                self.functions[name] = f
            if kind == "observer" and manifest.get("training_battle"):
                symbols = ["training_decision"]
                if "training/flat_inputs.cuh" in manifest["training_sources"]:
                    symbols.extend(("training_plan_inputs", "training_encode_tokens"))
                else:
                    symbols.append("training_policy_inputs")
                for symbol in symbols:
                    fn = ptr()
                    check(lib.cuModuleGetFunction(ctypes.byref(fn), h, symbol.encode()), symbol)
                    self.functions[symbol] = fn
            elif kind == "observer":
                # Older verified observer binaries use the uncached entry point.
                fn = ptr()
                status = lib.cuModuleGetFunction(ctypes.byref(fn), h, b"deck_prepare_mask")
                if status == 0:
                    self.functions["deck_prepare_mask"] = fn
                    for symbol in ("deck_mask_features", "deck_cache_relics"):
                        fn = ptr()
                        check(lib.cuModuleGetFunction(ctypes.byref(fn), h, symbol.encode()), symbol)
                        self.functions[symbol] = fn
                elif status != 500:  # CUDA_ERROR_NOT_FOUND
                    check(status, "deck_prepare_mask")
        lib.cuFuncSetAttribute.argtypes = [ptr, ctypes.c_int, ctypes.c_int]
        for name, cap in [("pack_short", 32), ("pack_medium", 64), ("pack_long", 161)]:
            check(
                lib.cuFuncSetAttribute(self.functions[name], 8, cap * 128 * 4),
                name + " shared limit",
            )
        out = torch.empty(2, device="cuda", dtype=torch.int64)
        self.launch("observer_layout", [out], [], 1, threads=1)
        actual = out.cpu().tolist()
        assert actual == layout, (actual, layout)
        mode = torch.empty(3, device="cuda", dtype=torch.int64)
        self.launch("packed_layout", [mode], [], 1, threads=1)
        assert mode.cpu().tolist() == [1, layout[0], 8]
        self.identity["observer"]["chain_addressing_version"] = 1
        if "branch_inputs.cubin" in manifest["files"]:
            path, checksum = binary("branch_inputs")
            self.bind_branch_observer(path, checksum, layout, allow_dense_mask=True)
        elif manifest.get("training_battle"):
            # A writer compiled with the rules' pile revisions lives inside the
            # already verified observer and uses its exact BattleContext layout.
            fn = ptr()
            rc = lib.cuModuleGetFunction(ctypes.byref(fn), observer_handle, b"branch_live_input_view")
            if rc == 0:
                self.bind_branch_functions(observer_handle, self.identity["observer"]["sha256"], layout,
                                           layout_kernel="observer_layout")
            elif rc != 500:
                check(rc, "branch_live_input_view")

    def bind_branch_observer(self, path, checksum, layout, *, allow_dense_mask=False):
        if "training_decision" not in self.functions:
            raise ValueError("branch inputs require the training decision interface")
        handle = ptr()
        check(lib.cuModuleLoad(ctypes.byref(handle), str(path).encode()), "load branch inputs")
        self.handles.append(handle)
        # Standalone successor writers and complete observers publish the same
        # two layout sizes under their respective entry points.
        fn = ptr()
        rc = lib.cuModuleGetFunction(ctypes.byref(fn), handle, b"successor_layout")
        if rc not in (0, 500):
            check(rc, "successor_layout")
        self.bind_branch_functions(handle, checksum, layout, allow_dense_mask=allow_dense_mask,
                                   layout_kernel="successor_layout" if rc == 0 else "observer_layout")

    def bind_branch_functions(self, handle, checksum, layout, *, allow_dense_mask=False,
                              layout_kernel="successor_layout"):
        fn = ptr()
        status = lib.cuModuleGetFunction(ctypes.byref(fn), handle, b"branch_live_legal_layout")
        if status and not (allow_dense_mask and status == 500):
            check(status, "branch_live_legal_layout")
        masked = status == 0
        if masked:
            self.functions["branch_live_legal_layout"] = fn
        vector_kernel = "branch_live_input_view" if masked else "branch_live_vectors"
        buttons = ptr()
        status = lib.cuModuleGetFunction(ctypes.byref(buttons), handle, b"branch_button_decision")
        if status == 0:
            self.functions["branch_button_decision"] = buttons
        elif status == 500:
            self.functions.pop("branch_button_decision", None)
        else:
            check(status, "branch_button_decision")
        turn = ptr()
        status = lib.cuModuleGetFunction(ctypes.byref(turn), handle, b"branch_turn_decision")
        if status == 0:
            self.functions["branch_turn_decision"] = turn
        elif status == 500:
            self.functions.pop("branch_turn_decision", None)
        else:
            check(status, "branch_turn_decision")
        vectors = ptr()
        status = lib.cuModuleGetFunction(ctypes.byref(vectors), handle, b"branch_policy_vectors")
        if status == 0:
            self.functions["branch_policy_vectors"] = vectors
        elif status == 500:
            self.functions.pop("branch_policy_vectors", None)
        else:
            check(status, "branch_policy_vectors")
        for name in (layout_kernel, "branch_live_size", "branch_live_decision", vector_kernel):
            fn = ptr()
            check(lib.cuModuleGetFunction(ctypes.byref(fn), handle, name.encode()), name)
            self.functions[name] = fn
        sizes = torch.empty(2, dtype=torch.int64, device="cuda")
        self.launch(layout_kernel, [sizes], [], 1, threads=1)
        if sizes.tolist() != list(layout):
            raise ValueError("branch inputs and rules have different state/action sizes")
        value = sizes.new_empty(1, dtype=torch.int32)
        self.launch("branch_live_size", [value], [], 1, threads=1)
        self.branch_bytes = value.item()
        selection_layout = ptr()
        status = lib.cuModuleGetFunction(ctypes.byref(selection_layout), handle, b"branch_frame_selection_layout")
        if status not in (0, 500):
            check(status, "branch_frame_selection_layout")
        self.branch_frame_selections = status == 0
        cached_slots = 121
        if self.branch_frame_selections:
            self.functions["branch_frame_selection_layout"] = selection_layout
            self.launch("branch_frame_selection_layout", [value], [], 1, threads=1)
            cached_slots = value.item()
            if cached_slots != 26:
                raise ValueError("unknown frame selection vector layout")
        else:
            self.functions.pop("branch_frame_selection_layout", None)
        if self.branch_bytes % 4 or self.branch_bytes < cached_slots * 64 * 4:
            raise ValueError("invalid per-branch student input layout")
        self.branch_mask_word = None
        if masked:
            self.launch("branch_live_legal_layout", [value], [], 1, threads=1)
            self.branch_mask_word = value.item()
            if not 0 <= self.branch_mask_word <= self.branch_bytes // 4 - 7:
                raise ValueError("legal mask outside per-branch input")
        self.identity["branch_inputs"] = {"sha256": checksum}

    def launch(self, name, tensors, ints, grid, threads=32, shared=0, after=None):
        assert not self.closed
        params = [ptr(x.data_ptr()) for x in tensors] + [ctypes.c_int(x) for x in ints]
        if after is not None:
            params.append(ptr(after.data_ptr()))
        args = (ptr * len(params))(*(ctypes.cast(ctypes.byref(x), ptr) for x in params))
        check(
            lib.cuLaunchKernel(
                self.functions[name],
                grid,
                1,
                1,
                threads,
                1,
                1,
                shared,
                ptr(torch.cuda.current_stream().cuda_stream),
                args,
                None,
            ),
            name,
        )

    def close(self):
        if self.closed:
            return
        torch.cuda.synchronize()
        for h in reversed(self.handles):
            check(lib.cuModuleUnload(h), "unload frame module")
        self.handles.clear()
        self.closed = True
