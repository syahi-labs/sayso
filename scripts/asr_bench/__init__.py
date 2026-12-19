"""Model-agnostic ASR bake-off harness, phase 1.

This package is intentionally runtime-agnostic: real STT backends are wired in as
implementations of `asr_bench.adapters.AsrAdapter` in later phases.
"""
