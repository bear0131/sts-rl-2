"""Additional PPO rounds and sampling time for one continuation."""

from itertools import count


def run_budget(completed_round, rounds, seconds):
    if rounds < 0:
        raise ValueError("--rounds must be nonnegative")
    if seconds is not None and seconds < 1:
        raise ValueError("--seconds must be positive")

    first = completed_round + 1
    if rounds == 0:
        return count(first), seconds
    return range(first, first + rounds), 2400 if seconds is None else seconds
