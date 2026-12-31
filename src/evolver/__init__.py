"""Evolver: an evolutionary loop where LLM agents propose code changes and a harness decides which win.

Each generation proposes, builds, benchmarks and verifies one candidate. State lives in SQLite (or
Postgres across hosts), and every paid call is reserved against a per-backend cap before it is sent.
"""

__version__ = "0.1.0"
