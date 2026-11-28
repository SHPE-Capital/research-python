"""D9 strategy registry: ``StrategySpec`` and the loader that builds specs from the protocol config.

A spec bundles what the chunk-major scheduler needs per strategy: id, grid domain (and its version from 0-B),
the ``signal_mask`` function, account-settings overrides, and the search budget and seed. The config-ID
namespace is ``<strategy id>:<grid version>``, so the same grid cell of two strategies never collides in the
audit trail. Reuse does not depend on the namespace: return paths are keyed by mask hash plus the account
hash, so strategies with identical account settings share them and different settings never do.

Protocol config shape (every tunable comes from here; nothing has a code default except the account base)::

    {"account": {...AccountConfig fields, nested "exit"/"fill" as mappings...},
     "strategies": [{"id": "breakout_a", "kind": "breakout", "grid": {GridDomain.from_mapping},
                     "budget": 200, "seed": 7, "account": {overrides, e.g. {"exit": {"initial_stop_atr": 2.0}}}}]}
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from shpe_research.calibration.standin.cache import account_hash
from shpe_research.features.momentum.wilder import ATR_LENGTH
from shpe_research.strategies.momentum.breakout.grid import Config, GridDomain, config_id, enumerate_configs
from shpe_research.strategies.momentum.breakout.indicator_cache import IndicatorCache
from shpe_research.strategies.momentum.breakout.signals import signal_mask as breakout_signal_mask
from shpe_research.trade.account_types import AccountConfig, MarketPanel, SignalMask

SignalMaskFn = Callable[[MarketPanel, Config, IndicatorCache], SignalMask]


def apply_overrides(base: Any, overrides: Mapping[str, Any]) -> Any:
    """``dataclasses.replace`` with nested mappings applied to nested dataclass fields; unknown fields raise."""
    names = {f.name for f in dataclasses.fields(base)}
    unknown = set(overrides) - names
    if unknown:
        raise ValueError(f"unknown {type(base).__name__} fields: {sorted(unknown)}")
    changes: dict[str, Any] = {}
    for k, v in overrides.items():
        cur = getattr(base, k)
        changes[k] = apply_overrides(cur, v) if dataclasses.is_dataclass(cur) and isinstance(v, Mapping) else v
    return dataclasses.replace(base, **changes)


@dataclass(frozen=True)
class StrategySpec:
    strategy_id: str
    domain: GridDomain
    signal_mask: SignalMaskFn
    budget: int  # candidates drawn from the grid for each chunk
    seed: int
    account_overrides: Mapping[str, Any] = field(default_factory=dict)
    atr_length: int = ATR_LENGTH  # which ATR array sizes/exits this strategy (part of the mask hash)

    def __post_init__(self) -> None:
        if not self.strategy_id or ":" in self.strategy_id:
            raise ValueError(f"invalid strategy id {self.strategy_id!r}")
        if self.budget <= 0:
            raise ValueError(f"{self.strategy_id}: budget must be positive")

    @property
    def grid_version(self) -> str:
        return self.domain.version

    @property
    def namespace(self) -> str:
        return f"{self.strategy_id}:{self.grid_version}"

    def account(self, base: AccountConfig) -> AccountConfig:
        return apply_overrides(base, self.account_overrides)

    def account_key(self, base: AccountConfig) -> str:
        return account_hash(self.account(base))

    def config_key(self, cfg: Config) -> str:
        return f"{self.namespace}/{config_id(cfg)}"

    def candidates(self) -> list[Config]:
        """``budget`` configs drawn without replacement by ``seed`` (all of them if the grid is smaller)."""
        grid = list(enumerate_configs(self.domain))
        if len(grid) <= self.budget:
            return grid
        pick = np.sort(np.random.default_rng(self.seed).choice(len(grid), size=self.budget, replace=False))
        return [grid[i] for i in pick]


# kind -> signal_mask function; extend with ``register_kind``
_KINDS: dict[str, SignalMaskFn] = {"breakout": breakout_signal_mask}


def register_kind(kind: str, fn: SignalMaskFn) -> None:
    _KINDS[kind] = fn


def account_from_config(protocol: Mapping[str, Any]) -> AccountConfig:
    return apply_overrides(AccountConfig(), protocol.get("account", {}))


def load_strategies(protocol: Mapping[str, Any], kinds: Mapping[str, SignalMaskFn] | None = None) -> list[StrategySpec]:
    """Specs for the strategies named in the protocol config, in config order.

    ``budget``, ``seed`` and ``grid`` are required per strategy (no code defaults); duplicate ids, unknown kinds
    and missing fields raise.
    """
    table = _KINDS if kinds is None else kinds
    entries: Sequence[Mapping[str, Any]] = protocol.get("strategies", ())
    if not entries:
        raise ValueError("protocol config names no strategies")
    specs: list[StrategySpec] = []
    for e in entries:
        missing = [k for k in ("id", "grid", "budget", "seed") if k not in e]
        if missing:
            raise ValueError(f"strategy entry {dict(e)!r} is missing {missing}")
        kind = e.get("kind", e["id"])
        if kind not in table:
            raise ValueError(f"strategy {e['id']!r}: unknown kind {kind!r}; known {sorted(table)}")
        specs.append(StrategySpec(
            strategy_id=str(e["id"]), domain=GridDomain.from_mapping(e["grid"]), signal_mask=table[kind],
            budget=int(e["budget"]), seed=int(e["seed"]), account_overrides=dict(e.get("account", {}))))
    ids = [s.strategy_id for s in specs]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate strategy ids in {ids}")
    account = account_from_config(protocol)
    for s in specs:
        s.account(account)  # fail fast on bad overrides
    return specs


__all__ = ["SignalMaskFn", "StrategySpec", "account_from_config", "apply_overrides", "load_strategies",
           "register_kind"]
