import numpy as np
import pytest
import torch

from mosaic.config import load_config
from mosaic.diffmosaic import (apply_scale, build_candidates, hard_cells, init_logits, optimise,
                               plan_scales, soft_cells, soft_usage, temperature, usage_penalty)
from mosaic.perceptual import blur_down
from mosaic.render import assemble_grid
from tests.conftest import ROOT


def test_temperature_schedule_is_geometric():
    assert temperature(0, 2000, 1.0, 0.01) == pytest.approx(1.0)
    assert temperature(1999, 2000, 1.0, 0.01) == pytest.approx(0.01)
    taus = [temperature(i, 11, 1.0, 0.01) for i in range(11)]
    ratios = np.array(taus[1:]) / np.array(taus[:-1])
    assert np.allclose(ratios, ratios[0])


def test_soft_render_equals_hard_render_when_tau_goes_to_zero():
    torch.manual_seed(0)
    theta = torch.randn(12, 5)
    cand = torch.rand(12, 5, 3, 4, 4)
    soft, p = soft_cells(theta, cand, tau=1e-4)
    hard = hard_cells(theta.argmax(1), cand)
    assert torch.allclose(soft, hard, atol=1e-6)
    assert torch.allclose(p.max(1).values, torch.ones(12))
    # and the assembled images match too
    assert torch.allclose(assemble_grid(soft, 3, 4), assemble_grid(hard, 3, 4), atol=1e-6)


def test_soft_render_tau_one_is_a_mixture():
    theta = torch.tensor([[2.0, 0.5, -1.0]])
    cand = torch.stack([torch.full((3, 2, 2), v) for v in (1.0, 0.0, 0.0)])[None]
    cells, p = soft_cells(theta, cand, tau=1.0)
    assert torch.allclose(p, torch.tensor([[0.786, 0.175, 0.039]]), atol=1e-3)
    assert torch.allclose(cells, torch.full_like(cells, float(p[0, 0])))


def test_init_logits_prefers_closest():
    dist = np.array([[1.0, 2.0, 3.0], [5.0, 0.5, 9.0]])
    theta = init_logits(dist)
    assert theta.argmax(1).tolist() == [0, 1]
    assert float(theta.std()) == pytest.approx(1.0)


def test_soft_usage_and_penalty():
    inverse = torch.tensor([[0, 1], [1, 2], [2, 0]])
    p = torch.tensor([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])  # tiles 0, 1, 2 used once
    u = soft_usage(p, inverse, 3)
    assert torch.allclose(u, torch.ones(3)) and usage_penalty(u) == 0
    p = torch.tensor([[0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])  # tile 1 twice, tile 0 once
    u = soft_usage(p, inverse, 3)
    assert u.tolist() == [1.0, 2.0, 0.0] and float(usage_penalty(u)) == 1.0
    assert float(soft_usage(torch.softmax(torch.randn(3, 2), 1), inverse, 3).sum()) == pytest.approx(3.0)


def test_plan_scales_follows_memory_rule():
    pool0, scales = plan_scales([16, 32, 64], 32, 60 * 32, 32, "down_then_blur")
    assert pool0 == 8
    assert [sc.factor for sc in scales] == [8, 16, 32]  # floor(sigma / 2)
    assert [sc.extra_pool for sc in scales] == [1, 2, 4]
    # the short side cap keeps at least min_loss_px pixels on a small grid
    _, scales = plan_scales([16, 32, 64], 32, 15 * 32, 64, "down_then_blur")
    assert all(15 * 32 // sc.factor >= 64 for sc in scales)
    pool0, _ = plan_scales([16, 32, 64], 32, 60 * 32, 64, "blur_then_down")
    assert pool0 == 1


def test_pooled_candidates_give_the_full_resolution_loss_input():
    """Box-pooling the candidates first is exact: same blurred image as at full res."""
    torch.manual_seed(0)
    rows, cols, s, k = 8, 10, 32, 3
    cand_full = torch.rand(rows * cols, k, 3, s, s)
    theta = torch.randn(rows * cols, k)
    sigmas = [16.0, 32.0]
    pool0, scales = plan_scales(sigmas, s, rows * s, 8, "down_then_blur")
    cand_pooled = torch.nn.functional.avg_pool2d(cand_full.flatten(0, 1), pool0).view(
        rows * cols, k, 3, s // pool0, s // pool0)
    full = assemble_grid(soft_cells(theta, cand_full, 0.5)[0], rows, cols)[None]
    work = assemble_grid(soft_cells(theta, cand_pooled, 0.5)[0], rows, cols)[None]
    for sigma, sc in zip(sigmas, scales):
        ref = blur_down(full, sigma, "down_then_blur")
        got = apply_scale(work, sc, "down_then_blur")
        assert got.shape == ref.shape
        assert torch.allclose(got, ref, atol=1e-5)


def test_small_config_applies_to_every_method():
    cfg = load_config(ROOT / "configs" / "b.yaml", small=True)
    assert (cfg.diff.k, cfg.diff.iters, cfg.rerank.k) == (8, 200, 8)
    cfg = load_config(ROOT / "configs" / "b2.yaml")
    assert cfg.method == "b" and cfg.diff.offset and cfg.diff.k == 32


@pytest.mark.parametrize("offset", [False, True])
def test_optimise_end_to_end_on_tiny_problem(tiny_lib, alex_judge, offset):
    from mosaic.assign import candidates_with_fallback
    from mosaic.baselines import cell_descriptors
    from mosaic.descriptors import build_index
    from mosaic.render import split_grid

    cfg = load_config(ROOT / "configs" / ("b2.yaml" if offset else "b.yaml"),
                      ["diff.iters=15", "diff.log_every=5", "diff.min_loss_px=32"])
    rows, cols, s, k = 6, 8, 32, 4
    target = torch.from_numpy(tiny_lib.tiles_lo[:1].astype(np.float32) / 255).permute(0, 3, 1, 2)
    target = torch.nn.functional.interpolate(target, size=(rows * s, cols * s), mode="bilinear")[0]
    cells = split_grid(target, rows, cols)
    queries = cell_descriptors(cells, 8)
    dist, ids, b1 = candidates_with_fallback(build_index(tiny_lib.desc), queries, k, 64)
    pool0, scales = plan_scales([16.0, 32.0], s, rows * s, 32, "down_then_blur")
    cand = build_candidates(tiny_lib, ids, cells, 0.3, pool0, "cpu")
    assert cand.shape == (rows * cols, k, 3, s // pool0, s // pool0)
    target_work = torch.nn.functional.avg_pool2d(target[None], pool0)
    res = optimise(cand, ids, dist, target_work, rows, cols, scales, alex_judge, cfg.diff,
                   unique=True, b1_ids=b1)
    assert len(np.unique(res.ids)) == rows * cols  # no duplicates
    assert all(res.ids[c] in ids[c] for c in range(rows * cols))
    assert len(res.history) == 4 and all(np.isfinite(h["total"]) for h in res.history)
    assert res.history[-1]["tau"] == pytest.approx(cfg.diff.tau_end)
    assert (res.offset is not None) == offset
    assert np.isfinite(res.info["hard_loss_final"]["total"])
