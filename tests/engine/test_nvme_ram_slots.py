"""RAM pool sizing for --moe-expert-source nvme."""

from types import SimpleNamespace
from unittest.mock import mock_open, patch

import pytest

from kernel_inference.engine.engine import _nvme_ram_slots

GIB = 2**30
SLOT = 18 * 2**20


def _meminfo(total_gib: float, available_gib: float) -> str:
    return f"MemTotal: {int(total_gib * GIB) // 1024} kB\nMemAvailable: {int(available_gib * GIB) // 1024} kB\n"


def test_explicit_budget():
    config = SimpleNamespace(moe_ram_cache_gib=9.0)
    assert _nvme_ram_slots(config, SLOT, 15360, floor=100) == 9 * GIB // SLOT


@pytest.mark.parametrize("total, available, reserve", [(91, 80, 6), (192, 180, 12)])  # 6 GiB, or MemTotal / 16
def test_auto_budget_leaves_a_reserve(total, available, reserve):
    config = SimpleNamespace(moe_ram_cache_gib=0.0)
    with patch("builtins.open", mock_open(read_data=_meminfo(total, available))):
        assert _nvme_ram_slots(config, SLOT, 15360, floor=100) == int((available - reserve) * GIB) // SLOT


def test_never_more_slots_than_experts():
    assert _nvme_ram_slots(SimpleNamespace(moe_ram_cache_gib=1000.0), SLOT, 4000, floor=100) == 4000


def test_too_little_ram_for_one_layer():
    with pytest.raises(ValueError, match="fewer than the 800"):
        _nvme_ram_slots(SimpleNamespace(moe_ram_cache_gib=1.0), SLOT, 15360, floor=800)
