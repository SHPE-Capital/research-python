"""B7/D6b cache keys: each key lists its fields and changing any one field changes the key."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from shpe_research.calibration.standin.keys import (
    IndicatorKey,
    PanelChunkKey,
    ReturnPathKey,
    SignalKey,
    asset_ids_hash,
    mask_hash,
)

PANEL = PanelChunkKey("d1", "u1", "2024-03-04", "a1", "c1", "float32")
IND = IndicatorKey("pid", 25, "ema", (20,), "code1")
SIG = SignalKey("sig_ema", ("k1", "k2"), (20, 50, 0.1), "r1")
RET = ReturnPathKey("d1", "u1", "exec1", "acct1", "code1", 25, "chunk1", "mh1")

ALT = {
    str: lambda v: v + "x",
    int: lambda v: v + 1,
    tuple: lambda v: (*v, 99),
}


@pytest.mark.parametrize("key", [PANEL, IND, SIG, RET], ids=lambda k: type(k).__name__)
def test_every_field_is_listed_and_changes_the_key(key):
    assert set(key.fields()) == {f.name for f in dataclasses.fields(key)}
    for f in dataclasses.fields(key):
        changed = dataclasses.replace(key, **{f.name: ALT[type(getattr(key, f.name))](getattr(key, f.name))})
        assert changed.id != key.id, f"{type(key).__name__}.{f.name} is not part of the key"


def test_keys_are_deterministic_and_layers_do_not_collide():
    assert PANEL.id == dataclasses.replace(PANEL).id
    assert len(PANEL.id) == 32
    assert len({PANEL.id, IND.id, SIG.id, RET.id}) == 4


def test_numpy_scalars_in_params_match_python_values():
    a = IndicatorKey("p", 1, "ema", (np.int64(20),), "c")
    b = IndicatorKey("p", 1, "ema", (20,), "c")
    assert a.id == b.id


def test_float_params_distinguish_close_values():
    a = SignalKey("s", (), (0.1,), "r")
    b = SignalKey("s", (), (0.1 + 1e-12,), "r")
    assert a.id != b.id


def test_no_strategy_id_in_panel_or_indicator_keys():
    for key in (PANEL, IND):
        assert not any("strategy" in n for n in key.fields())


def test_mask_hash_depends_on_mask_shape_and_atr_key():
    m = np.zeros((3, 8), dtype=bool)
    m[1, 2] = True
    base = mask_hash(m, "atr1")
    assert base == mask_hash(m.copy(), "atr1")
    flipped = m.copy()
    flipped[2, 7] = True
    assert mask_hash(flipped, "atr1") != base
    assert mask_hash(m, "atr2") != base
    assert mask_hash(m.reshape(2, 12), "atr1") != base  # same bits, different shape
    with pytest.raises(ValueError):
        mask_hash(m.astype(np.uint8), "atr1")


def test_asset_ids_hash_is_order_and_content_sensitive():
    assert asset_ids_hash(["A", "B"]) != asset_ids_hash(["B", "A"])
    assert asset_ids_hash(["A", "B"]) != asset_ids_hash(["A", "C"])
