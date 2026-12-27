"""Greedy reinsertion methods. The algorithms are in ``native/reinsertion.cpp``."""
from network_dismantling.greedy_reinsertion._native import ReinsertionCriterion, greedy_reinsertion

__all__ = ["ReinsertionCriterion", "greedy_reinsertion"]
