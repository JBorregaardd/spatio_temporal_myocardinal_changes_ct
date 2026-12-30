"""Tests for the attribution maps of the valve classifier (``valve_attention.py`` and ``valve.py attention``)."""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "side_project" / "valve_planes"))

torch = pytest.importorskip("torch")

import valve  # noqa: E402
import valve_attention as va  # noqa: E402


class FakeAttention(torch.nn.Module):
    """Single-head self-attention shaped like timm's ``EvaAttention`` (``fused_attn`` flag and ``attn_drop``)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.qkv = torch.nn.Linear(dim, 3 * dim)
        self.attn_drop = torch.nn.Dropout(0.0)
        self.fused_attn = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self.qkv(x).unsqueeze(1).chunk(3, dim=-1)
        if self.fused_attn:
            out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        else:
            out = self.attn_drop((q @ k.transpose(-2, -1) / q.shape[-1] ** 0.5).softmax(-1)) @ v
        return x + out[:, 0]


class FakePatchEmbed(torch.nn.Module):
    """Patch embedding with a strided convolution ``proj``, like PRIMUS' ``PatchEmbed``."""

    def __init__(self, dim: int, patch: int) -> None:
        super().__init__()
        self.proj = torch.nn.Conv3d(1, dim, patch, stride=patch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class FakePrimus(torch.nn.Module):
    """Tiny classifier with the PRIMUS layout: ``down_projection``, ``eva`` blocks, mean pooling and a head."""

    def __init__(self, dim: int = 8, patch: int = 4, depth: int = 2) -> None:
        super().__init__()
        self.down_projection = FakePatchEmbed(dim, patch)
        self.eva = torch.nn.Sequential(*(FakeAttention(dim) for _ in range(depth)))
        self.head = torch.nn.Linear(dim, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.down_projection(x).flatten(2).transpose(1, 2)
        return self.head(self.eva(tokens).mean(1))


def test_rollout_of_uniform_attention_is_uniform() -> None:
    tokens = 5
    uniform = torch.full((tokens, tokens), 1 / tokens)
    rollout = va.attention_rollout(iter([uniform, uniform]))
    assert torch.allclose(rollout.sum(-1), torch.ones(tokens))
    expected = 0.25 * torch.eye(tokens) + 0.75 / tokens
    assert torch.allclose(rollout, expected, atol=1e-6)


def test_gradient_relevance_ignores_negative_contributions() -> None:
    attention = torch.ones(2, 3, 3) / 3
    negative = va.weighted_attention(attention, -torch.ones(2, 3, 3))
    assert torch.allclose(va.gradient_relevance(iter([negative])), torch.eye(3))
    positive = va.weighted_attention(attention, torch.stack([torch.ones(3, 3), -torch.ones(3, 3)]))
    assert torch.allclose(positive, torch.full((3, 3), 1 / 6))
    assert torch.allclose(va.gradient_relevance(iter([positive])), torch.eye(3) + 1 / 6)


def test_token_map_puts_contribution_at_the_token() -> None:
    matrix = torch.zeros(8, 8)
    matrix[:, 7] = 1
    heat = va.token_map(matrix, (2, 2, 2), (4, 4, 4))
    assert heat.shape == (4, 4, 4)
    assert np.unravel_index(heat.argmax(), heat.shape) == (3, 3, 3)
    assert heat[0, 0, 0] == pytest.approx(0)


def test_occlusion_positions_reach_the_border() -> None:
    assert va.occlusion_positions(96, 16, 8) == list(range(0, 81, 8))
    assert va.occlusion_positions(10, 4, 4) == [0, 4, 6]


def test_occlusion_map_averages_overlapping_cubes() -> None:
    heat = va.occlusion_map([((0, 0, 0), 1.0), ((2, 0, 0), 3.0)], (6, 4, 4), 4)
    assert heat[0, 0, 0] == 1.0
    assert heat[2, 0, 0] == 2.0
    assert heat[5, 0, 0] == 3.0


def test_map_statistics_of_a_map_at_the_valve() -> None:
    shape = (20, 20, 20)
    regions = va.valve_regions(shape, voxel_mm=1.0, slab_mm=2.0, radius_mm=3.0)
    heat = np.zeros(shape)
    heat[9:11, 9:11, 9:11] = 1
    heat[0, 0, 0] = -5
    stats = va.map_statistics(heat, regions, voxel_mm=1.0)
    assert stats["valve_share"] == pytest.approx(1.0)
    assert stats["valve_enrichment"] == pytest.approx(1 / regions["valve"].mean())
    assert stats["com_offset_mm"] == pytest.approx(0, abs=1e-9)
    flat = va.map_statistics(np.ones(shape), regions, voxel_mm=1.0)
    assert flat["slab_enrichment"] == pytest.approx(1.0)


def test_centre_planes_have_the_normal_vertical() -> None:
    volume = np.zeros((4, 6, 8))
    planes = va.centre_planes(volume)
    assert [plane.shape for plane in planes] == [(6, 4), (8, 4), (8, 6)]


def test_attention_maps_record_every_block_and_restore_fused_attention() -> None:
    torch.manual_seed(0)
    model = FakePrimus().eval()
    image = torch.randn(1, 1, 8, 8, 8)
    maps = va.attention_maps(model, image, target=1)
    assert set(maps) == {"rollout", "gradient"}
    for heat in maps.values():
        assert heat.shape == (8, 8, 8)
        assert np.isfinite(heat).all()
    assert all(block.fused_attn for block in model.eva)
    assert maps["gradient"].std() > 0.1 * abs(maps["gradient"].mean())
    assert va.primus_grid(model, (8, 8, 8)) == (2, 2, 2)


def test_occlusion_of_an_irrelevant_model_is_zero() -> None:
    model = FakePrimus().eval()
    torch.nn.init.zeros_(model.head.weight)
    heat = va.occlusion(model, torch.randn(1, 1, 8, 8, 8), target=0, patch=4, stride=4, baseline="blur", batch_size=3)
    assert heat.shape == (8, 8, 8)
    assert np.allclose(heat, 0, atol=1e-6)


def test_choose_attention_scans() -> None:
    rows = [{"case_id": f"c{i}", "fold": "0", "label": 0, "pred": 0, "loss": 0.1} for i in range(5)]
    rows += [{"case_id": f"o{i}", "fold": "1", "label": 1, "pred": 1, "loss": 0.1} for i in range(5)]
    rows += [{"case_id": f"w{i}", "fold": "2", "label": 1, "pred": 0, "loss": i} for i in range(3)]
    chosen = valve.choose_attention_scans(rows, 2, seed=0)
    assert [row["case_id"][0] for row in chosen] == ["c", "c", "o", "o", "w", "w"]
    assert [row["case_id"] for row in chosen[-2:]] == ["w2", "w1"]
    assert chosen == valve.choose_attention_scans(rows, 2, seed=0)


def test_fold_of_scans_uses_the_validating_fold(tmp_path: Path) -> None:
    splits = [{"train": ["b"], "val": ["a"], "test": ["t"]}, {"train": ["a"], "val": ["b"], "test": ["t"]}]
    assert valve.fold_of_scans(splits, ["a", "b", "t"]) == {"a": "0", "b": "1", "t": "0"}
    ids_file = tmp_path / "ids.txt"
    ids_file.write_text("a\n\nb\n")
    assert valve.read_scan_ids(str(ids_file)) == ["a", "b"]
    assert valve.read_scan_ids("a, b") == ["a", "b"]


def test_display_scale_removes_a_constant_floor() -> None:
    volume = np.full((10, 10, 10), 1.0)
    volume[5, 5, 5] = 1.001
    stretched = va.display_scale(volume, low=1, high=100)
    assert stretched[0, 0, 0] == 0
    assert stretched[5, 5, 5] == pytest.approx(1)
    assert not va.display_scale(np.ones((4, 4, 4))).any()


def test_replot_redraws_the_figures_from_the_saved_maps(tmp_path: Path) -> None:
    (tmp_path / "maps").mkdir()
    (tmp_path / "scans").mkdir()
    (tmp_path / "manifest.json").write_text('{"slab_mm": 4.0, "voxel_mm": 0.5, "title": "test"}')
    (tmp_path / "attention_summary.csv").write_text(
        "case_id,fold,label,pred,p_open,title\na,0,closed,closed,0.1,a\nb,1,open,closed,0.4,b\n"
    )
    for case_id in ("a", "b"):
        maps = {method: np.random.rand(16, 16, 16).astype(np.float16) for method in va.METHODS}
        np.savez(tmp_path / "maps" / f"{case_id}.npz", image=np.random.rand(16, 16, 16).astype(np.float16), **maps)
    va.replot(tmp_path, "mitral")
    assert {path.name for path in (tmp_path / "scans").iterdir()} == {"mitral_a.png", "mitral_b.png"}
    assert (tmp_path / "mitral_mean_maps.png").exists()


def test_typical_scan_is_the_correct_scan_closest_to_the_mean() -> None:
    pattern = np.random.default_rng(0).random((6, 6, 6))
    scans = [
        ({"case_id": "wrong", "label": "open", "pred": "closed"}, pattern),
        ({"case_id": "typical", "label": "closed", "pred": "closed"}, pattern + 0.01 * pattern**2),
        ({"case_id": "odd", "label": "closed", "pred": "closed"}, 1 - pattern**3),
    ]
    assert va.typical_scan(scans)[0]["case_id"] == "typical"
    assert va.typical_scan(scans[:1])[0]["case_id"] == "wrong"
