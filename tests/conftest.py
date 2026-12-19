"""Shared pytest setup.

Cutoff tests pass ``now`` explicitly. Historical fixture runs opt into
``allow_stale_clock`` or ``--allow-stale-clock`` instead of a global freeze.
"""
