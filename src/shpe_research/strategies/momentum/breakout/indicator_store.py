"""B7: persisted indicator and signal store, one directory per array entry beside the panel chunk.

``PersistedIndicatorCache`` is an ``IndicatorCache`` whose misses go to disk first:

    <panel chunk dir>/store/<kind>-<key id>/{0.npy | <name>.npy ..., meta.json}

Lookup order per array: in-process dict, then the on-disk entry opened memory-mapped read-only, then compute
and write. Entries are written to a temp directory and renamed into place (``meta.json`` is inside, so a
visible entry is always complete); two processes racing on one miss both compute the same bytes and the
loser discards its copy. The key id comes from an injected ``StoreKeys`` (``calibration.keys.ChunkKeys``)
that lists every input explicitly: panel chunk id, warm-up length, indicator name, parameters and code
version for indicators; the indicator keys read, threshold parameters and readiness rule version for
signals. Strategies share indicator entries because no key holds a strategy id.

Values are saved exactly as computed, so a reused array is byte-identical to a recomputed one. The Numba
kernels or the NumPy reference run underneath (``SHPE_MOMENTUM_NUMBA``); the active path is part of the key
via the code version. ``build_chunks_parallel`` fills the store for many chunks with a process pool.
"""

from __future__ import annotations

import json
import os
import shutil
import uuid
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from shpe_research.features.momentum.wilder import ATR_LENGTH
from shpe_research.strategies.momentum.breakout.grid import Config
from shpe_research.strategies.momentum.breakout.indicator_cache import IndicatorCache
from shpe_research.strategies.momentum.breakout.signals import signal_mask
from shpe_research.trade.account_types import MarketPanel

STORE_DIR = "store"
META = "meta.json"
LAYERS = ("indicator", "signal")
_INDICATOR_KINDS = frozenset({"atr", "adx", "prec_high", "ema", "vwap", "rvol"})


class StoreKeys(Protocol):
    """Key factory injected by the caller (see ``shpe_research.calibration.standin.keys.ChunkKeys``)."""

    def indicator_id(self, name: str, params: tuple[Any, ...]) -> str: ...

    def signal_id(self, name: str, threshold_params: tuple[Any, ...], reads: tuple[str, ...]) -> str: ...


@dataclass
class LayerStats:
    hits: int = 0  # found on disk, mapped
    misses: int = 0  # computed and written
    new_chunks: int = 0  # chunks whose store directory this cache created
    bytes_written: int = 0
    bytes_mapped: int = 0  # bytes of entries opened from disk (mapped, not read until touched)

    def add(self, other: LayerStats) -> None:
        for f in ("hits", "misses", "new_chunks", "bytes_written", "bytes_mapped"):
            setattr(self, f, getattr(self, f) + getattr(other, f))


@dataclass
class StoreStats:
    """Counters per layer ("indicator", "signal"); E1 reads these."""

    layers: dict[str, LayerStats] = field(default_factory=lambda: {name: LayerStats() for name in LAYERS})

    def merge(self, other: StoreStats) -> None:
        for name, s in other.layers.items():
            self.layers[name].add(s)

    def as_dict(self) -> dict[str, dict[str, int]]:
        return {name: dict(vars(s)) for name, s in self.layers.items()}


def _describe(key: tuple[Any, ...]) -> tuple[str, str, tuple[Any, ...], list[tuple[Any, ...]]]:
    """(layer, kind, parameters, indicator cache keys read) for an ``IndicatorCache`` key."""
    kind, params = str(key[0]), tuple(key[1:])
    atr = ("atr", ATR_LENGTH)
    if kind in _INDICATOR_KINDS:
        return "indicator", kind, params, []
    if kind == "readiness":
        return "signal", kind, params, [atr]
    if kind == "sig_breakout":
        return "signal", kind, params, [("prec_high", params[0]), atr]
    if kind == "sig_adx":
        return "signal", kind, params, [("adx", params[0])]
    if kind == "sig_ema":
        return "signal", kind, params, [("ema", params[0]), ("ema", params[1]), atr]
    if kind == "sig_rvol":
        return "signal", kind, params, [("rvol", params[0])]
    if kind == "sig_vwap":
        return "signal", kind, params, [("vwap",), atr]
    raise KeyError(f"no persistence rule for cache key {key!r}")


def _arrays_of(value: Any) -> tuple[str, dict[str, np.ndarray]]:
    if isinstance(value, np.ndarray):
        return "array", {"0": value}
    if isinstance(value, tuple):
        return "tuple", {str(i): v for i, v in enumerate(value)}
    if isinstance(value, dict):
        return "dict", dict(value)
    raise TypeError(f"cannot persist value of type {type(value).__name__}")


def _entry_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.glob("*.npy"))


class PersistedIndicatorCache(IndicatorCache):
    """``IndicatorCache`` backed by ``<chunk_dir>/store``; use plain ``IndicatorCache`` for no persistence."""

    def __init__(self, panel: MarketPanel, chunk_dir: str | Path, keys: StoreKeys) -> None:
        super().__init__(panel)
        self.chunk_dir = Path(chunk_dir)
        self.root = self.chunk_dir / STORE_DIR
        self.keys = keys
        self.stats = StoreStats()
        self._ids: dict[tuple[Any, ...], str] = {}
        self._fresh = not self.root.exists()  # no store yet for this chunk: first write per layer is a new chunk
        self._counted: set[str] = set()

    # keys ---------------------------------------------------------------
    def _id(self, key: tuple[Any, ...]) -> str:
        if key not in self._ids:
            layer, kind, params, reads = _describe(key)
            if layer == "indicator":
                self._ids[key] = self.keys.indicator_id(kind, params)
            else:
                read_ids = tuple(self._id(r) for r in reads)
                self._ids[key] = self.keys.signal_id(kind, params, read_ids)
        return self._ids[key]

    def entry_path(self, key: tuple[Any, ...]) -> Path:
        return self.root / f"{key[0]}-{self._id(key)}"

    # lookup -------------------------------------------------------------
    def _get(self, key: tuple[Any, ...], compute: Callable[[], Any]) -> Any:
        kind = str(key[0])
        if key in self._store:
            self.hits[kind] += 1
            return self._store[key]
        self.misses[kind] += 1  # distinct array materialised in this process (from disk or computed)
        layer = _describe(key)[0]
        stats = self.stats.layers[layer]
        path = self.entry_path(key)
        if path.is_dir():
            val = self._open(path)
            stats.hits += 1
            stats.bytes_mapped += _entry_bytes(path)
        else:
            stats.misses += 1
            val = self._write(path, compute(), layer)
        self._store[key] = val
        return val

    @staticmethod
    def _open(path: Path) -> Any:
        meta = json.loads((path / META).read_text(encoding="utf-8"))
        arrs = {n: np.load(path / f"{n}.npy", mmap_mode="r") for n in meta["names"]}
        if meta["container"] == "array":
            return arrs["0"]
        if meta["container"] == "tuple":
            return tuple(arrs[n] for n in meta["names"])
        return {n: arrs[n] for n in meta["names"]}

    def _write(self, path: Path, value: Any, layer: str) -> Any:
        stats = self.stats.layers[layer]
        container, arrays = _arrays_of(value)
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}")
        tmp.mkdir()
        try:
            for name, arr in arrays.items():
                np.save(tmp / f"{name}.npy", np.ascontiguousarray(arr))
            (tmp / META).write_text(json.dumps({"container": container, "names": list(arrays)}), encoding="utf-8")
            size = _entry_bytes(tmp)
            try:
                os.rename(tmp, path)
                stats.bytes_written += size
                if self._fresh and layer not in self._counted:
                    self._counted.add(layer)
                    stats.new_chunks += 1
            except OSError:
                if not path.is_dir():  # not a lost race: a real failure
                    raise
        finally:
            if tmp.exists():
                shutil.rmtree(tmp, ignore_errors=True)
        return self._open(path)  # same object type on first run and later runs


def open_store_cache(panel: MarketPanel, chunk_dir: str | Path, keys: StoreKeys) -> PersistedIndicatorCache:
    return PersistedIndicatorCache(panel, chunk_dir, keys)


# ------------------------------------------------------------------------------------ parallel cold builds
# loader(chunk_index) -> (panel, chunk_dir, keys). Must be picklable (a module-level function or a partial).
ChunkLoader = Callable[[int], tuple[MarketPanel, "str | Path", StoreKeys]]


def warm_cache(cache: PersistedIndicatorCache, configs: Sequence[Config]) -> None:
    """Materialise every indicator, readiness mask and signal the configs need (a no-op for stored entries)."""
    for cfg in configs:
        signal_mask(cache.panel, cfg, cache)


def _build_one(loader: ChunkLoader, index: int, configs: Sequence[Config]) -> tuple[int, StoreStats]:
    panel, chunk_dir, keys = loader(index)
    cache = PersistedIndicatorCache(panel, chunk_dir, keys)
    warm_cache(cache, configs)
    return index, cache.stats


def build_chunks_parallel(
    loader: ChunkLoader, indices: Sequence[int], configs: Sequence[Config], workers: int = 1
) -> StoreStats:
    """Fill the store for chunks ``indices`` (processes across chunks); returns merged counters.

    ``workers <= 1`` runs inline. Safe to run concurrently with other builders or readers of the same store.
    """
    total = StoreStats()
    if workers <= 1 or len(indices) <= 1:
        for i in indices:
            total.merge(_build_one(loader, i, configs)[1])
        return total
    with ProcessPoolExecutor(max_workers=min(workers, len(indices))) as ex:
        for _, st in ex.map(_build_one, [loader] * len(indices), indices, [configs] * len(indices)):
            total.merge(st)
    return total


__all__ = [
    "LAYERS",
    "ChunkLoader",
    "LayerStats",
    "PersistedIndicatorCache",
    "StoreKeys",
    "StoreStats",
    "build_chunks_parallel",
    "open_store_cache",
    "warm_cache",
]
