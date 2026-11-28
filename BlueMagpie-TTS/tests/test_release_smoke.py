"""發行版烟雾測試：不需預訓練權重或音檔，只在 CPU 上驗證核心介面。

這些測試守住三件事：
1. 套件公開介面可匯入（含 vendored VoxCPM2 聲學堆疊）。
2. ProjectionAdapter 的殘差 MLP 為零初始化，warm-start 時等价於 RMSNorm + Linear。
3. 批次推論引擎的設定物件可正常建構。
"""

import pytest
import torch

import bluemagpie
from bluemagpie import AdapterConfig, ProjectionAdapter
from bluemagpie.adapter import RMSNorm


def test_public_api_importable():
    for name in bluemagpie.__all__:
        assert hasattr(bluemagpie, name), f"公開介面缺少 {name}"


def test_serving_engine_importable():
    from bluemagpie.serving import EngineConfig

    assert EngineConfig is not None


def test_adapter_config_defaults():
    config = AdapterConfig()
    assert config.num_residual_blocks == 1
    assert config.ffn_mult == 2.0
    assert config.rms_norm_eps == pytest.approx(1.0e-6)


def test_adapter_output_shape():
    torch.manual_seed(0)
    adapter = ProjectionAdapter(8, 16, AdapterConfig(num_residual_blocks=2))
    hidden = torch.randn(2, 5, 8)
    assert adapter(hidden).shape == (2, 5, 16)


def test_residual_blocks_are_zero_initialized():
    """零初始化的輸出投影，讓 adapter 在 init 時恰为 RMSNorm + Linear。"""
    torch.manual_seed(0)
    adapter = ProjectionAdapter(8, 16, AdapterConfig(num_residual_blocks=3))
    for block in adapter.blocks:
        assert torch.count_nonzero(block.down_proj.weight) == 0

    hidden = torch.randn(2, 5, 8)
    expected = adapter.proj(adapter.norm(hidden))
    assert torch.allclose(adapter(hidden), expected, atol=1e-6)


def test_residual_blocks_take_effect_once_trained():
    """殘差區塊確實接在前向路徑上：改動權重後輸出必須改變。"""
    torch.manual_seed(0)
    adapter = ProjectionAdapter(8, 16, AdapterConfig(num_residual_blocks=1))
    hidden = torch.randn(2, 5, 8)
    before = adapter(hidden).clone()
    with torch.no_grad():
        adapter.blocks[0].down_proj.weight.add_(0.05)
    assert not torch.allclose(adapter(hidden), before, atol=1e-6)


def test_rmsnorm_matches_definition():
    norm = RMSNorm(4)
    hidden = torch.tensor([[3.0, 4.0, 0.0, 0.0]])
    variance = hidden.pow(2).mean(dim=-1, keepdim=True)
    expected = hidden * torch.rsqrt(variance + norm.eps)
    assert torch.allclose(norm(hidden), expected, atol=1e-6)


def test_adapter_is_dtype_preserving():
    torch.manual_seed(0)
    adapter = ProjectionAdapter(8, 16, AdapterConfig()).to(torch.float32)
    hidden = torch.randn(1, 3, 8, dtype=torch.float32)
    assert adapter(hidden).dtype == torch.float32
