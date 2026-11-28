"""B7/D6b cache keys: every input that can change a reused result is an explicit field of its key.

A missing field is a silent wrong answer, so each key is a frozen dataclass whose fields are the full list
of inputs (the unit tests change each field and expect a different key). Keys are SHA-256 digests of the
canonical JSON of ``layer`` + fields, truncated to 32 hex characters.

Layers (see handoff/agents/r6-reuse.md):
    PanelChunkKey   data version, universe schedule version, week start, asset-id hash, calendar version, dtype
    IndicatorKey    panel chunk id, warm-up sessions, indicator name, parameters, code version
    SignalKey       indicator keys read, threshold parameters, readiness rule version
    mask_hash       SHA-256 of the packed final boolean mask and the ATR array key
    ReturnPathKey   context + chunk + mask hash (account settings in the context)

Indicator and panel keys hold no strategy id, so strategies share them. Weights never appear in a key.
``ChunkKeys`` adapts these keys to the ``StoreKeys`` protocol used by the strategies layer's indicator store
(strategies sits below calibration, so the store receives keys by injection instead of importing this file).
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from shpe_research.data.panel import read_meta

KEY_LEN = 32
# arrays that determine indicator values (eligible.npy is the universe mask; the universe schedule version covers it)
_BAR_FILES = ("open", "high", "low", "close", "volume", "session_index")


def _digest(layer: str, fields: dict[str, Any]) -> str:
    blob = json.dumps({"layer": layer, **fields}, sort_keys=True, separators=(",", ":"), default=repr)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:KEY_LEN]


def _canon(x: Any) -> Any:
    """Params as JSON-stable values (numpy scalars to Python, floats via repr round-trip)."""
    if isinstance(x, (tuple, list)):
        return [_canon(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    return x


class _Key:
    """Mixin: ``fields()`` lists every dataclass field; ``id`` is the digest."""

    layer: str = ""

    def fields(self) -> dict[str, Any]:
        return {f.name: _canon(getattr(self, f.name)) for f in dataclasses.fields(self)}  # type: ignore[arg-type]

    @property
    def id(self) -> str:
        return _digest(self.layer, self.fields())


@dataclass(frozen=True)
class PanelChunkKey(_Key):
    """Identity of a (possibly prefix-extended) panel chunk. ``data_version`` must change when any bar does."""

    data_version: str
    universe_version: str
    week_start: str
    asset_ids_hash: str
    calendar_version: str
    dtype: str
    layer = "panel"


@dataclass(frozen=True)
class IndicatorKey(_Key):
    panel_chunk_id: str
    warmup_sessions: int
    name: str
    params: tuple[Any, ...]
    code_version: str
    layer = "indicator"


@dataclass(frozen=True)
class SignalKey(_Key):
    name: str
    indicator_keys: tuple[str, ...]
    threshold_params: tuple[Any, ...]
    readiness_rule_version: str
    layer = "signal"


def mask_hash(signal: np.ndarray, atr_key: str) -> str:
    """SHA-256 over the packed final boolean mask (and its shape) and the ATR array key."""
    sig = np.asarray(signal)
    if sig.dtype != np.bool_:
        raise ValueError("mask must be a bool array")
    h = hashlib.sha256()
    h.update(json.dumps({"shape": list(sig.shape), "atr_key": atr_key}, sort_keys=True).encode("utf-8"))
    h.update(np.packbits(sig, axis=None).tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class ReturnPathKey(_Key):
    data_version: str
    universe_version: str
    execution_model: str
    account_hash: str
    code_version: str
    warmup_sessions: int
    chunk_id: str
    mask_hash: str
    layer = "return_path"


# -------------------------------------------------------------------------------------- code versions
def _source_hash(paths: Sequence[Path]) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(p.name.encode("utf-8"))
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def _momentum_dir() -> Path:
    mod = importlib.import_module("shpe_research.features.momentum")
    return Path(next(iter(mod.__path__)))


def momentum_code_version() -> str:
    """Hash of every ``features/momentum`` source file plus the active path (Numba kernels vs NumPy reference)."""
    wilder = importlib.import_module("shpe_research.features.momentum.wilder")
    path = "numba" if wilder.use_numba() else "numpy"
    return f"{_source_hash(list(_momentum_dir().glob('*.py')))}-{path}"


def readiness_rule_version() -> str:
    return _source_hash([_momentum_dir() / "readiness.py"])


# -------------------------------------------------------------------------------------- panel hashing
def chunk_data_hash(chunk_dirs: Sequence[str | Path]) -> str:
    """Content hash of the bar arrays of ``chunk_dirs`` in order (reads each file once; ~1 GB/s)."""
    h = hashlib.sha256()
    for d in chunk_dirs:
        for name in _BAR_FILES:
            with open(Path(d) / f"{name}.npy", "rb") as fh:
                for block in iter(lambda: fh.read(1 << 24), b""):
                    h.update(block)
    return h.hexdigest()[:KEY_LEN]


def asset_ids_hash(asset_ids: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(asset_ids).encode("utf-8")).hexdigest()[:KEY_LEN]


def file_hash(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:KEY_LEN]


@dataclass(frozen=True)
class ChunkKeys:
    """Key factory for one panel chunk; implements the indicator store's ``StoreKeys`` protocol."""

    panel: PanelChunkKey
    warmup_sessions: int
    code_version: str
    readiness_version: str

    @classmethod
    def from_chunk_dirs(
        cls,
        chunk_dirs: Sequence[str | Path],
        universe_version: str,
        warmup_sessions: int,
        data_version: str | None = None,
    ) -> ChunkKeys:
        """Keys for the panel built from ``chunk_dirs`` (earlier warm-up chunks first, the chunk itself last).

        ``data_version`` defaults to the content hash of every bar array involved, so one changed bar changes
        the panel chunk id and with it every indicator and signal key. The week start, asset ids and dtype come
        from the last chunk's meta; the calendar version is the content hash of its ``minute_ts.npy``.
        """
        dirs = [Path(d) for d in chunk_dirs]
        meta = read_meta(dirs[-1])
        panel = PanelChunkKey(
            data_version=data_version if data_version is not None else chunk_data_hash(dirs),
            universe_version=universe_version,
            week_start=meta["sessions"][0],
            asset_ids_hash=asset_ids_hash(meta["asset_ids"]),
            calendar_version=file_hash(dirs[-1] / "minute_ts.npy"),
            dtype=meta["dtype"],
        )
        return cls(panel, int(warmup_sessions), momentum_code_version(), readiness_rule_version())

    def indicator_id(self, name: str, params: tuple[Any, ...]) -> str:
        return IndicatorKey(self.panel.id, self.warmup_sessions, name, tuple(params), self.code_version).id

    def signal_id(self, name: str, threshold_params: tuple[Any, ...], reads: tuple[str, ...]) -> str:
        return SignalKey(name, tuple(reads), tuple(threshold_params), self.readiness_version).id
