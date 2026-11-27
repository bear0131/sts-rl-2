from .run_device import artifact_directory, ptr, lib, check
from pathlib import Path
import ctypes, hashlib, json
import torch

P = artifact_directory()


class FrameModules:
    def __init__(self, layout, *, deck=False, schema=None):
        self.handles = []
        self.functions = {}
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
