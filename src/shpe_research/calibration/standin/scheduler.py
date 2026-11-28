"""D9 chunk-major scheduler: one panel open and one indicator build per chunk, shared by every strategy.

For each week chunk, in order: open the panel (memory-mapped), open one ``PersistedIndicatorCache`` over it,
then for every strategy build the masks of its candidates (indicator and signal arrays are built or mapped
once; a second strategy finds them in the shared cache) and evaluate them through ``EvalCache.evaluate_chunk``.
Strategies whose account settings hash equal share return paths through the mask hash; different account
settings put the paths under a different ``PathContext`` and never share.

Resume: after a chunk finishes for all strategies, its per-strategy returns are written atomically to
``<progress_dir>/<run fingerprint>/chunk-NNNN.npz``. A rerun after a kill skips finished chunks without opening
them. The fingerprint covers the context, account hashes, candidates (budget and seed), chunk ids and warm-up
lengths, so a changed input starts a fresh progress set. A chunk interrupted midway is redone from the
return-path cache (its replays are already stored, so nothing is replayed twice).

Counters (E1): per strategy and shared, for the indicator/signal store (hits, misses, new chunks, bytes) and the
return-path layer (hits, misses, new, bytes, dedupe). Counters describe the work of this run only; chunks
restored from progress appear under ``chunks.resumed``.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from shpe_research.calibration.standin.cache import ChunkKey, ChunkValue, EvalCache, MaskedConfig, PathContext
from shpe_research.calibration.standin.strategies import StrategySpec
from shpe_research.strategies.momentum.breakout.grid import Config
from shpe_research.strategies.momentum.breakout.indicator_store import (
    LAYERS,
    PersistedIndicatorCache,
    StoreKeys,
)
from shpe_research.trade.account_fast import prepare_panel, simulate_account_fast
from shpe_research.trade.account_types import AccountConfig, MarketPanel

_COUNT_FIELDS = ("trades", "rejections", "ambiguous", "unresolved")


@dataclass(frozen=True)
class ChunkRef:
    """Cheap, known-upfront identity of a chunk (no data read): needed to resume without opening it."""

    chunk_id: str  # panel chunk id (``ChunkKeys.panel.id``)
    chunk: ChunkKey
    warmup_sessions: int = 0


@dataclass(frozen=True)
class OpenedChunk:
    panel: MarketPanel
    chunk_dir: Path
    keys: StoreKeys


Loader = Callable[[int], OpenedChunk]  # chunk index -> opened chunk (called once per processed chunk)


@dataclass(frozen=True)
class RunContext:
    data_version: str
    universe_version: str
    execution_model: str
    code_version: str


@dataclass
class StrategyArtifact:
    """Everything one strategy produced: a return path per candidate over all chunks, plus trade counters."""

    strategy_id: str
    grid_version: str
    config_keys: list[str]
    returns: np.ndarray  # (n_configs, n_sessions) float64
    counts: np.ndarray  # (n_configs, 4) int64: trades, rejections, ambiguous, unresolved

    def digest(self) -> str:
        h = hashlib.sha256(json.dumps([self.strategy_id, self.grid_version, self.config_keys]).encode())
        h.update(np.ascontiguousarray(self.returns, dtype=np.float64).tobytes())
        h.update(np.ascontiguousarray(self.counts, dtype=np.int64).tobytes())
        return h.hexdigest()


@dataclass
class RunResult:
    artifacts: dict[str, StrategyArtifact]
    report: dict[str, Any]


def _zero_store() -> dict[str, dict[str, int]]:
    return {layer: {"hits": 0, "misses": 0, "new_chunks": 0, "bytes_written": 0, "bytes_mapped": 0}
            for layer in LAYERS}


def _add(into: dict[str, Any], other: Mapping[str, Any]) -> None:
    for k, v in other.items():
        if isinstance(v, Mapping):
            _add(into.setdefault(k, {}), v)
        else:
            into[k] = into.get(k, 0) + v


def _diff(after: Mapping[str, Any], before: Mapping[str, Any]) -> dict[str, Any]:
    return {k: _diff(v, before[k]) if isinstance(v, Mapping) else v - before[k] for k, v in after.items()}


class ChunkMajorScheduler:
    def __init__(
        self,
        specs: Sequence[StrategySpec],
        base_account: AccountConfig,
        context: RunContext,
        chunks: Sequence[ChunkRef],
        loader: Loader,
        cache: EvalCache,
        cutoff: str | pd.Timestamp,
        progress_dir: str | Path | None = None,
    ) -> None:
        if cache.granularity != "chunk":
            raise NotImplementedError("the scheduler replays whole chunks; use EvalCache(granularity='chunk')")
        ids = [s.strategy_id for s in specs]
        if not specs or len(set(ids)) != len(ids):
            raise ValueError(f"need at least one strategy with unique ids, got {ids}")
        self.specs, self.base_account, self.context = list(specs), base_account, context
        self.chunks, self.loader, self.cache, self.cutoff = list(chunks), loader, cache, cutoff
        self.candidates: dict[str, list[Config]] = {s.strategy_id: s.candidates() for s in self.specs}
        self.accounts = {s.strategy_id: s.account(base_account) for s in self.specs}
        self.fingerprint = self._fingerprint()
        self.progress_dir = (Path(progress_dir) / self.fingerprint) if progress_dir is not None else None
        self.chunks_opened = 0

    # ------------------------------------------------------------------ resume bookkeeping
    def _fingerprint(self) -> str:
        payload = {
            "ctx": vars(self.context),
            "chunks": [[c.chunk_id, c.chunk.week_start, list(c.chunk.sessions), c.warmup_sessions]
                       for c in self.chunks],
            "strategies": [[s.namespace, s.account_key(self.base_account), s.atr_length,
                            [s.config_key(c) for c in self.candidates[s.strategy_id]]] for s in self.specs],
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:24]

    def _progress_file(self, i: int) -> Path | None:
        return None if self.progress_dir is None else self.progress_dir / f"chunk-{i:05d}.npz"

    def _save_chunk(self, i: int, out: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
        path = self._progress_file(i)
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {}
        for sid, (ret, cnt) in out.items():
            arrays[f"{sid}.returns"], arrays[f"{sid}.counts"] = ret, cnt
        tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}")
        with open(tmp, "wb") as fh:
            np.savez(fh, **arrays)
        os.replace(tmp, path)

    def _load_chunk(self, i: int) -> dict[str, tuple[np.ndarray, np.ndarray]] | None:
        path = self._progress_file(i)
        if path is None or not path.exists():
            return None
        try:
            with np.load(path, allow_pickle=False) as z:
                out = {s.strategy_id: (z[f"{s.strategy_id}.returns"], z[f"{s.strategy_id}.counts"])
                       for s in self.specs}
        except (OSError, ValueError, KeyError):  # torn or foreign file: redo the chunk
            return None
        n_sess = len(self.chunks[i].chunk.sessions)
        for sid, (ret, cnt) in out.items():
            if ret.shape != (len(self.candidates[sid]), n_sess) or cnt.shape != (len(self.candidates[sid]), 4):
                return None
        return out

    # ------------------------------------------------------------------ one chunk
    def _replayer(self, panel: MarketPanel, mask_by_id: dict[str, np.ndarray], atr_by_id: dict[str, np.ndarray],
                  account: AccountConfig, warmup: int, prepared: dict[tuple[str, int], Any]):
        from shpe_research.trade.account_types import SignalMask

        def replay(cid: str, lo: int, hi: int) -> ChunkValue:
            pk = (account.ranking, account.liquidity_lookback)
            if pk not in prepared:
                prepared[pk] = prepare_panel(panel, *pk)
            r = simulate_account_fast(prepared[pk], SignalMask(mask_by_id[cid], atr_by_id[cid]), account,
                                      warmup_sessions=warmup)
            return ChunkValue(np.asarray(r.daily_returns, dtype=np.float64), int(r.summary["trades"]),
                              int(r.summary["rejections"]), int(r.ambiguous_bars), int(r.unresolved_positions))

        return replay

    def _run_chunk(self, i: int, report: dict[str, Any]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        ref = self.chunks[i]
        opened = self.loader(i)
        self.chunks_opened += 1
        icache = PersistedIndicatorCache(opened.panel, opened.chunk_dir, opened.keys)
        prepared: dict[tuple[str, int], Any] = {}
        out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for spec in self.specs:
            sid = spec.strategy_id
            account = self.accounts[sid]
            cfgs = self.candidates[sid]
            before_store = icache.stats.as_dict()
            before_paths = dict(self.cache.path_counters)
            before_dedupe = dict(self.cache.dedupe)

            atr_key = opened.keys.indicator_id("atr", (spec.atr_length,))
            masked: list[MaskedConfig] = []
            mask_by_id: dict[str, np.ndarray] = {}
            atr_by_id: dict[str, np.ndarray] = {}
            for cfg in cfgs:
                m = spec.signal_mask(opened.panel, cfg, icache)
                key = spec.config_key(cfg)
                mask_by_id[key], atr_by_id[key] = m.signal, m.atr
                masked.append(MaskedConfig(key, m.signal, atr_key))
            ctx = PathContext(self.context.data_version, self.context.universe_version,
                              self.context.execution_model, spec.account_key(self.base_account),
                              self.context.code_version, ref.warmup_sessions)
            replay = self._replayer(opened.panel, mask_by_id, atr_by_id, account, ref.warmup_sessions, prepared)
            vals = self.cache.evaluate_chunk(ctx, ref.chunk, masked, replay, self.cutoff)

            ret = np.stack([vals[mc.config_id].returns for mc in masked])
            cnt = np.array([[getattr(vals[mc.config_id], f) for f in _COUNT_FIELDS] for mc in masked],
                           dtype=np.int64)
            out[sid] = (ret, cnt)

            mine = {
                "candidates": len(cfgs),
                "indicator_store": _diff(icache.stats.as_dict(), before_store),
                "return_paths": _diff(dict(self.cache.path_counters), before_paths),
                "dedupe": _diff(dict(self.cache.dedupe), before_dedupe),
            }
            _add(report["strategies"][sid], mine)
        _add(report["shared"]["indicator_store"], icache.stats.as_dict())
        return out

    # ------------------------------------------------------------------ run
    def run(self) -> RunResult:
        report: dict[str, Any] = {
            "fingerprint": self.fingerprint,
            "chunks": {"total": len(self.chunks), "processed": [], "resumed": []},
            "strategies": {s.strategy_id: {"namespace": s.namespace} for s in self.specs},
            "shared": {"indicator_store": _zero_store(), "return_paths": {}, "dedupe": {}},
        }
        start_paths, start_dedupe = dict(self.cache.path_counters), dict(self.cache.dedupe)
        per_chunk: list[dict[str, tuple[np.ndarray, np.ndarray]]] = []
        for i in range(len(self.chunks)):
            done = self._load_chunk(i)
            if done is not None:
                report["chunks"]["resumed"].append(i)
            else:
                done = self._run_chunk(i, report)
                self._save_chunk(i, done)
                report["chunks"]["processed"].append(i)
            per_chunk.append(done)
        report["shared"]["return_paths"] = _diff(dict(self.cache.path_counters), start_paths)
        report["shared"]["dedupe"] = _diff(dict(self.cache.dedupe), start_dedupe)
        report["shared"]["panel_chunks_opened"] = self.chunks_opened

        artifacts: dict[str, StrategyArtifact] = {}
        for s in self.specs:
            sid = s.strategy_id
            n = len(self.candidates[sid])
            ret = np.concatenate([c[sid][0] for c in per_chunk], axis=1) if per_chunk else np.zeros((n, 0))
            cnt = sum((c[sid][1] for c in per_chunk), np.zeros((n, 4), dtype=np.int64))
            artifacts[sid] = StrategyArtifact(sid, s.grid_version, [s.config_key(c) for c in self.candidates[sid]],
                                              ret, cnt)
        return RunResult(artifacts, report)


__all__ = ["ChunkMajorScheduler", "ChunkRef", "OpenedChunk", "RunContext", "RunResult", "StrategyArtifact"]
