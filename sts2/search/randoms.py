import numpy as np


class GameRandomStreams:
    """Separate policy/search streams keyed by the globally unique game seed."""

    version = "independent-games-pcg64-v1"

    def __init__(self, seed, first_game_seed, count):
        self.upper = [
            np.random.default_rng(
                np.random.SeedSequence([seed, first_game_seed + i, 0])
            )
            for i in range(count)
        ]
        self.search = [
            np.random.default_rng(
                np.random.SeedSequence([seed, first_game_seed + i, 1])
            )
            for i in range(count)
        ]

    def nonce(self, index):
        return int(self.search[index].bit_generator.random_raw())

    def action(self, index, probabilities):
        probabilities = np.asarray(probabilities, dtype=np.float64)
        if (
            not np.isfinite(probabilities).all()
            or (probabilities < 0).any()
            or probabilities.sum() <= 0
        ):
            raise ValueError("invalid policy probabilities")
        cumulative = np.cumsum(probabilities)
        # Inverse-CDF categorical sampling; independent of completion order.
        return int(
            np.searchsorted(
                cumulative, self.upper[index].random() * cumulative[-1], side="right"
            )
        )

    def state_dict(self):
        return dict(
            version=self.version,
            upper=[r.bit_generator.state for r in self.upper],
            search=[r.bit_generator.state for r in self.search],
        )

    def load_state_dict(self, state):
        if (
            state["version"] != self.version
            or len(state["upper"]) != len(self.upper)
            or len(state["search"]) != len(self.search)
        ):
            raise ValueError("incompatible per-game RNG state")
        for kind in ("upper", "search"):
            for rng, saved in zip(getattr(self, kind), state[kind], strict=True):
                rng.bit_generator.state = saved
