"""Where does the valve classifier look? Attribution maps of the fold models on the valve crops, for ``valve.py attention``.

Three maps are made per scan, each on the 96³ crop grid (axes u, v and the flow normal, valve centre in the middle):

    occlusion  drop of the predicted class probability when a cube of the crop is replaced by a baseline (the crop
               mean, or the crop blurred so only the fine structure such as the leaflets is removed); independent of
               the architecture, and directly answers which region changes the decision
    rollout    attention rollout (Abnar & Zuidema 2020): the head-averaged attention of all blocks, with the residual
               as identity, multiplied through the network; averaged over the output tokens because the model
               mean-pools them
    gradient   gradient-weighted attention relevance (Chefer et al. 2021): like rollout, but every attention map is
               weighted by its gradient of the predicted class logit, so the map is class specific; the identity
               the relevance starts from is subtracted, as it would give every token the same 1/N under mean
               pooling (with a class token it falls on the class token and drops out by itself)

The token maps (12³) are upsampled to the crop. Every map is summarised by the share of its (positive) attribution
within ``slab_mm`` of the valve plane and within ``radius_mm`` of the valve axis in that slab (the valve itself), and
by that share divided by the volume fraction (enrichment; 1 = no preference). As the crops all share one orientation,
the maps are also averaged per class.

It runs with GloViTa's Python, from the GloViTa clone, on the manifest written by ``valve.py attention``:

    cd ~/image_classification
    .venv/bin/python ~/spatio_temporal_myocardinal_changes_ct/side_project/valve_planes/valve_attention.py \
        <manifest.json> <output folder>

``--replot <output folder> <valve>`` redraws the figures from the saved maps without the model (any Python with numpy,
matplotlib and torch). The figure names start with the valve (``aortic_`` or ``mitral_``).
"""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

METHODS = ("occlusion", "rollout", "gradient")
PLOTTED_METHODS = ("occlusion", "gradient")
PLANES = ("En face", "Long axis A", "Long axis B")
LABEL_NAMES = {0: "closed", 1: "open"}


def attention_rollout(attentions: Iterator[torch.Tensor], residual: float = 0.5) -> torch.Tensor:
    """Multiply the head-averaged attention of all blocks, with the residual connection as identity.

    Args:
        attentions: Head-averaged attention of every block in order, each of shape (tokens, tokens).
        residual: Weight of the identity added for the residual connection.

    Returns:
        Rollout matrix (tokens, tokens): row i is how much output token i draws from each input token.
    """
    rollout = None
    for attention in attentions:
        mixed = (1 - residual) * attention.float()
        mixed += residual * torch.eye(mixed.shape[0], device=mixed.device)
        mixed /= mixed.sum(-1, keepdim=True)
        rollout = mixed if rollout is None else mixed @ rollout
    return rollout


def weighted_attention(attention: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
    """Gradient-weighted attention of one block: ``mean_heads(max(grad * attention, 0))``.

    Args:
        attention: Attention of shape (..., heads, tokens, tokens).
        grad: Gradient of the target logit with respect to ``attention``, of the same shape.

    Returns:
        Tensor of shape (..., tokens, tokens).
    """
    return (grad.float() * attention.float()).clamp(min=0).mean(-3)


def gradient_relevance(weighted_attentions: Iterator[torch.Tensor]) -> torch.Tensor:
    """Accumulate the gradient-weighted attention relevance of Chefer et al. (2021).

    Every block adds ``A @ R`` to the relevance ``R``, which starts as identity, with ``A`` the output of
    ``weighted_attention``.

    Args:
        weighted_attentions: Output of ``weighted_attention`` of every block in order, each (tokens, tokens).

    Returns:
        Relevance matrix (tokens, tokens).
    """
    relevance = None
    for weighted in weighted_attentions:
        if relevance is None:
            relevance = torch.eye(weighted.shape[0], device=weighted.device)
        relevance = relevance + weighted @ relevance
    return relevance


def token_map(matrix: torch.Tensor, grid: tuple[int, int, int], shape: tuple[int, int, int]) -> np.ndarray:
    """Turn a token-to-token matrix into a voxel map of the input tokens' contribution to the mean-pooled output.

    Args:
        matrix: Rollout or relevance matrix (tokens, tokens); leading register tokens are left out of the map.
        grid: Token grid of the crop, e.g. (12, 12, 12).
        shape: Crop shape to upsample to, e.g. (96, 96, 96).

    Returns:
        Map of the crop shape.
    """
    tokens = math.prod(grid)
    contribution = matrix[:, -tokens:].float().mean(0).reshape(1, 1, *grid)
    return F.interpolate(contribution, size=shape, mode="trilinear", align_corners=False)[0, 0].cpu().numpy()


def occlusion_positions(size: int, patch: int, stride: int) -> list[int]:
    """Start indices of the occluding cubes along one axis, so the last one ends at the border.

    Args:
        size: Crop size along the axis.
        patch: Cube edge in voxels.
        stride: Step between cubes in voxels.

    Returns:
        The start indices.
    """
    starts = list(range(0, size - patch + 1, stride))
    if starts[-1] != size - patch:
        starts.append(size - patch)
    return starts


def occlusion_map(
    drops: list[tuple[tuple[int, int, int], float]], shape: tuple[int, int, int], patch: int
) -> np.ndarray:
    """Spread the probability drop of every occluded cube over its voxels and average where cubes overlap.

    Args:
        drops: (start index of the cube, drop of the predicted class probability) per cube.
        shape: Crop shape.
        patch: Cube edge in voxels.

    Returns:
        Map of the crop shape.
    """
    total, count = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    for (i, j, k), drop in drops:
        total[i : i + patch, j : j + patch, k : k + patch] += drop
        count[i : i + patch, j : j + patch, k : k + patch] += 1
    return total / np.maximum(count, 1)


def valve_regions(shape: tuple[int, int, int], voxel_mm: float, slab_mm: float, radius_mm: float) -> dict[str, Any]:
    """Masks of the slab around the valve plane and of the valve (slab within a radius of the valve axis).

    The valve centre is the crop centre and the flow normal the last axis.

    Args:
        shape: Crop shape.
        voxel_mm: Voxel size in mm.
        slab_mm: Half thickness of the slab in mm.
        radius_mm: Radius around the valve axis in mm.

    Returns:
        ``{"slab": mask, "valve": mask}``.
    """
    centre = [(size - 1) / 2 for size in shape]
    u, v, n = np.meshgrid(*(np.arange(size) - c for size, c in zip(shape, centre)), indexing="ij")
    slab = np.abs(n) * voxel_mm <= slab_mm
    return {"slab": slab, "valve": slab & (np.hypot(u, v) * voxel_mm <= radius_mm)}


def map_statistics(attribution: np.ndarray, regions: dict[str, np.ndarray], voxel_mm: float) -> dict[str, float]:
    """Share and enrichment of the positive attribution in each region, and its centre of mass.

    Args:
        attribution: Map of the crop shape.
        regions: Output of ``valve_regions``.
        voxel_mm: Voxel size in mm.

    Returns:
        ``<region>_share`` and ``<region>_enrichment`` per region, ``com_offset_mm`` (distance of the centre of mass
        from the valve centre) and ``com_normal_mm`` (its position along the flow normal).
    """
    positive = np.clip(attribution, 0, None)
    total = positive.sum()
    stats: dict[str, float] = {}
    for name, mask in regions.items():
        share = float(positive[mask].sum() / total) if total > 0 else math.nan
        stats[f"{name}_share"] = share
        stats[f"{name}_enrichment"] = share / float(mask.mean())
    if total > 0:
        centre = np.array([(size - 1) / 2 for size in attribution.shape])
        coords = np.indices(attribution.shape).reshape(3, -1)
        com = (coords * positive.reshape(-1)).sum(1) / total - centre
        stats["com_offset_mm"] = float(np.linalg.norm(com) * voxel_mm)
        stats["com_normal_mm"] = float(com[2] * voxel_mm)
    else:
        stats["com_offset_mm"] = stats["com_normal_mm"] = math.nan
    return stats


def centre_planes(volume: np.ndarray) -> list[np.ndarray]:
    """The en-face and the two long-axis planes through the crop centre, with the flow normal vertical.

    Args:
        volume: Array of shape (u, v, n).

    Returns:
        [en face (v rows, u columns), long axis A (n rows, u columns), long axis B (n rows, v columns)].
    """
    cu, cv, cn = (size // 2 for size in volume.shape)
    return [volume[:, :, cn].T, volume[:, cv, :].T, volume[cu, :, :].T]


class AttentionRecorder:
    """Record the head-averaged attention of every EVA block of a PRIMUS encoder, and its gradient-weighted version.

    timm's ``EvaAttention`` normally uses the fused kernel, which never forms the attention matrix. The recorder turns
    that off and hooks ``attn_drop``, which receives the softmax attention (it is the identity in eval mode). Only the
    head averages are kept (one tokens x tokens matrix per block), so the full attention of the 40 blocks of the
    nnFoundation ViT is never held twice.
    """

    def __init__(self, model: torch.nn.Module) -> None:
        """Find the attention modules of ``model``.

        Args:
            model: The classifier.

        Raises:
            ValueError: If the model has no EVA attention.
        """
        self.modules = [
            module for module in model.modules() if hasattr(module, "fused_attn") and hasattr(module, "attn_drop")
        ]
        if not self.modules:
            raise ValueError("No EVA attention found; attention maps need the nnFoundation ViT (PRIMUS).")
        self.attentions: list[torch.Tensor] = []
        self.weighted: dict[int, torch.Tensor] = {}
        self.handles: list[Any] = []

    def __enter__(self) -> AttentionRecorder:
        """Switch to the explicit attention and start recording."""
        for module in self.modules:
            module.fused_attn = False
            self.handles.append(module.attn_drop.register_forward_hook(self._record))
        return self

    def __exit__(self, *exc: object) -> None:
        """Stop recording and switch back to the fused attention."""
        for handle in self.handles:
            handle.remove()
        for module in self.modules:
            module.fused_attn = True
        self.handles.clear()

    def _record(self, module: torch.nn.Module, inputs: tuple[torch.Tensor], output: torch.Tensor) -> None:
        index = len(self.attentions)
        self.attentions.append(output.detach().float().mean(-3))
        if output.requires_grad:
            attention = output.detach()
            output.register_hook(lambda grad: self.weighted.__setitem__(index, weighted_attention(attention, grad)))

    def clear(self) -> None:
        """Forget the recorded attention."""
        self.attentions.clear()
        self.weighted.clear()


def primus_grid(model: torch.nn.Module, shape: tuple[int, int, int]) -> tuple[int, int, int]:
    """Token grid of the PRIMUS encoder for a crop shape.

    Args:
        model: The classifier.
        shape: Crop shape.

    Returns:
        Number of tokens along each axis.
    """
    for module in model.modules():
        if hasattr(module, "down_projection") and hasattr(module, "eva"):
            stride = module.down_projection.proj.stride
            return tuple(size // step for size, step in zip(shape, stride))
    raise ValueError("No PRIMUS encoder found in the model.")


def attention_maps(model: torch.nn.Module, image: torch.Tensor, target: int) -> dict[str, np.ndarray]:
    """Rollout and gradient-weighted relevance of one crop, from one forward and backward pass.

    Args:
        model: The classifier, on the device of ``image``.
        image: Crop of shape (1, channels, u, v, n).
        target: Class whose logit the gradient is taken of.

    Returns:
        ``{"rollout": map, "gradient": map}`` of the crop shape.
    """
    shape = tuple(image.shape[2:])
    grid = primus_grid(model, shape)
    image = image.detach().clone().requires_grad_(True)
    with AttentionRecorder(model) as recorder:
        with torch.autocast(image.device.type, dtype=torch.bfloat16, enabled=image.is_cuda):
            logits = model(image)
        model.zero_grad(set_to_none=True)
        logits[0, target].backward()
        attentions = [attention[0] for attention in recorder.attentions]
        weighted = [recorder.weighted[index][0] for index in range(len(attentions))]
        recorder.clear()
    relevance = gradient_relevance(iter(weighted))
    relevance -= torch.eye(relevance.shape[0], device=relevance.device)
    maps = {
        "rollout": token_map(attention_rollout(iter(attentions)), grid, shape),
        "gradient": token_map(relevance, grid, shape),
    }
    model.zero_grad(set_to_none=True)
    return maps


@torch.no_grad()
def predict(model: torch.nn.Module, images: torch.Tensor) -> torch.Tensor:
    """Class probabilities of a batch of crops.

    Args:
        model: The classifier.
        images: Batch of crops (batch, channels, u, v, n).

    Returns:
        Softmax probabilities (batch, classes).
    """
    with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=images.is_cuda):
        return model(images).float().softmax(-1)


def occlusion(
    model: torch.nn.Module, image: torch.Tensor, target: int, patch: int, stride: int, baseline: str, batch_size: int
) -> np.ndarray:
    """Occlusion sensitivity: drop of the target probability when each cube is replaced by the baseline.

    Args:
        model: The classifier, on the device of ``image``.
        image: Crop of shape (1, channels, u, v, n).
        target: Class whose probability is followed.
        patch: Cube edge in voxels.
        stride: Step between cubes in voxels.
        baseline: ``"mean"`` (the crop mean) or ``"blur"`` (the crop smoothed with a Gaussian of 4 voxels = 2 mm).
        batch_size: Occluded crops per forward pass.

    Returns:
        Map of the crop shape.
    """
    shape = tuple(image.shape[2:])
    if baseline == "blur":
        from scipy.ndimage import gaussian_filter

        filled = torch.from_numpy(gaussian_filter(image[0].cpu().numpy(), sigma=(0, 4, 4, 4))).to(image)
    else:
        filled = image[0].mean().expand_as(image[0])
    reference = predict(model, image)[0, target].item()
    starts = [
        (i, j, k)
        for i in occlusion_positions(shape[0], patch, stride)
        for j in occlusion_positions(shape[1], patch, stride)
        for k in occlusion_positions(shape[2], patch, stride)
    ]
    drops = []
    for first in range(0, len(starts), batch_size):
        chunk = starts[first : first + batch_size]
        batch = image.repeat(len(chunk), 1, 1, 1, 1)
        for row, (i, j, k) in enumerate(chunk):
            box = (slice(None), slice(i, i + patch), slice(j, j + patch), slice(k, k + patch))
            batch[row][box] = filled[box]
        probabilities = predict(model, batch)[:, target].tolist()
        drops += [(start, reference - probability) for start, probability in zip(chunk, probabilities)]
    return occlusion_map(drops, shape, patch)


def load_fold(run_dir: Path, fold: str, dataset_dir: Path, device: torch.device) -> tuple[torch.nn.Module, Any]:
    """Load the best model of one fold and the GloViTa test dataset of ``dataset_dir`` with the run's preprocessing.

    Args:
        run_dir: Run folder holding the fold folders.
        fold: Fold folder name.
        dataset_dir: GloViTa dataset folder whose test split holds the scans.
        device: Device to put the model on.

    Returns:
        Tuple of (model in eval mode, ``Generic3DDataset`` of the test split).
    """
    from glovita.cli.infer import _load_model, _load_run_config
    from glovita.configs.root import resolve_encoder_input_shape
    from glovita.datasets.factory import build_dataloaders
    from glovita.models.factory import use_finetuned_checkpoint
    from glovita.models.preprocessing import resolve_encoder_preprocessing_defaults

    checkpoint = run_dir / fold / "checkpoints" / "best.pt"
    run_config = _load_run_config(checkpoint)
    data = run_config.data.model_copy(update={"data_root_dir": dataset_dir, "fold": None})
    model_config = use_finetuned_checkpoint(
        run_config.model, checkpoint, torch.load(checkpoint, map_location="cpu", mmap=True)
    )
    resolve_encoder_input_shape(data, model_config)
    preprocessing = resolve_encoder_preprocessing_defaults(model_config.encoder).as_kwargs()
    dataloading = run_config.dataloading.model_copy(update={"num_workers": 0})
    _, _, test_loader = build_dataloaders(data, dataloading, encoder_preprocessing=preprocessing)
    model = _load_model(checkpoint).to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, test_loader.dataset


def display_scale(volume: np.ndarray, low: float = 1.0, high: float = 99.5) -> np.ndarray:
    """Stretch a map to [0, 1] between two of its percentiles, so a constant floor does not hide its structure.

    Args:
        volume: Map of the crop shape.
        low: Percentile shown as 0 (and transparent).
        high: Percentile shown as 1.

    Returns:
        The stretched map; zeros if the map is constant.
    """
    bottom, top = np.percentile(volume, [low, high])
    if top <= bottom:
        return np.zeros_like(volume, dtype=np.float32)
    return np.clip((volume - bottom) / (top - bottom), 0, 1).astype(np.float32)


def figure_tools() -> tuple[Any, Any, Any]:
    """Pyplot with the repository's plot style applied, the style module and the colour map of the attribution maps.

    Matplotlib is imported here, so the model part of the script runs without it. The attribution colour map is a warm
    ramp from the style's colours (dark red, vermilion, ochre), as it is drawn over the grey CT.

    Returns:
        ``(pyplot, plot_style, attribution colour map)``.
    """
    import sys

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from spatio_temporal_myocardinal_changes_ct import plot_style

    plot_style.apply_style()
    ochre = plot_style.HUES["ochre"]
    colors = [plot_style.DIVERGING_COLORS[-2], plot_style.HUES["vermilion"], ochre, plot_style.light(ochre, 0.5)]
    return plt, plot_style, LinearSegmentedColormap.from_list("attribution", colors)


def draw_overlay(axis: Any, plane: np.ndarray, heat: np.ndarray, limits: np.ndarray, cmap: Any) -> None:
    """Draw a grey plane with a stretched map over it, more opaque where the map is high.

    Args:
        axis: Matplotlib axis.
        plane: Image plane.
        heat: Map plane from ``display_scale``, in [0, 1].
        limits: Grey value limits of the image.
        cmap: Colour map of the map, from ``figure_tools``.
    """
    axis.imshow(plane, cmap="gray", vmin=limits[0], vmax=limits[1], origin="lower")
    axis.imshow(heat, cmap=cmap, vmin=0, vmax=1, alpha=0.6 * np.sqrt(heat), origin="lower")


def label_grid(axes: np.ndarray, column_labels: list[str], row_labels: list[str]) -> None:
    """Hide the ticks of an image grid, write the column labels above the first row and the row labels on the left.

    Args:
        axes: 2D array of axes.
        column_labels: Label of every column.
        row_labels: Label of every row.
    """
    for axis in axes.flat:
        axis.set_xticks([])
        axis.set_yticks([])
    for axis, label in zip(axes[0], column_labels):
        axis.xaxis.set_label_position("top")
        axis.set_xlabel(label)
    for axis, label in zip(axes[:, 0], row_labels):
        axis.set_ylabel(label)


def add_attribution_colorbar(fig: Any, axes: np.ndarray, cmap: Any) -> None:
    """Add the labelled colour bar of the attribution maps under the figure.

    It runs from low to high without numbers, as every map is stretched on its own (``display_scale``).

    Args:
        fig: The figure.
        axes: Its axes.
        cmap: Colour map of the maps.
    """
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    colorbar = fig.colorbar(
        ScalarMappable(Normalize(0, 1), cmap), ax=axes, orientation="horizontal", shrink=0.6, aspect=30
    )
    colorbar.set_ticks([0, 1], labels=["Low", "High"])
    colorbar.set_label("Importance for the predicted class")


def overlay_figure(image: np.ndarray, maps: dict[str, np.ndarray], path: Path) -> None:
    """Plot the crop and the maps of ``PLOTTED_METHODS`` over it on the three centre planes.

    Each map is stretched between its 1st and 99.5th percentile over the whole crop (``display_scale``).

    Args:
        image: Crop (u, v, n).
        maps: Method to map of the crop shape.
        path: PNG to write.
    """
    plt, _, cmap = figure_tools()
    maps = {method: maps[method] for method in PLOTTED_METHODS if method in maps}
    rows = 1 + len(maps)
    fig, axes = plt.subplots(rows, 3, figsize=(9, 3 * rows + 1), squeeze=False, layout="constrained")
    planes = centre_planes(image)
    limits = np.percentile(image, [1, 99])
    for column, plane in enumerate(planes):
        axes[0, column].imshow(plane, cmap="gray", vmin=limits[0], vmax=limits[1], origin="lower")
    for row, (method, attribution) in enumerate(maps.items(), start=1):
        stretched = display_scale(np.clip(attribution, 0, None))
        for column, (plane, heat) in enumerate(zip(planes, centre_planes(stretched))):
            draw_overlay(axes[row, column], plane, heat, limits, cmap)
    label_grid(axes, list(PLANES), ["Crop", *(method.capitalize() for method in maps)])
    if maps:
        add_attribution_colorbar(fig, axes, cmap)
    fig.savefig(path)
    plt.close(fig)


def typical_scan(scans: list[tuple[dict[str, Any], np.ndarray]]) -> tuple[dict[str, Any], np.ndarray]:
    """The scan whose crop correlates best with the mean crop, among the correctly classified ones if there are any.

    Args:
        scans: ``(row, crop)`` of the scans of one predicted class, the row with ``label`` and ``pred``.

    Returns:
        The ``(row, crop)`` of the typical scan.
    """
    mean_crop = np.mean([crop for _, crop in scans], axis=0).ravel()
    candidates = [scan for scan in scans if scan[0]["label"] == scan[0]["pred"]] or scans
    return max(candidates, key=lambda scan: np.corrcoef(scan[1].ravel(), mean_crop)[0, 1])


def mean_figure(
    scans: dict[int, list[tuple[dict[str, Any], np.ndarray]]],
    maps: dict[int, dict[str, list[np.ndarray]]],
    path: Path,
) -> None:
    """Plot the mean normalised map of ``PLOTTED_METHODS`` per class over a typical scan on the three centre planes.

    The background is one real scan (``typical_scan``), because the mean of the crops is blurred by the differences in
    anatomy between the patients.

    Each mean map is stretched between its 1st and 99.5th percentile over the whole crop (``display_scale``). The
    panels are small, so the labels stay readable when the wide figure is scaled to the page. The number of scans per
    class is printed for the caption.

    Args:
        scans: Predicted class to the ``(row, crop)`` of its scans.
        maps: Class to method to its maps, each normalised to a positive sum of 1.
        path: PNG to write.
    """
    plt, _, cmap = figure_tools()
    classes = sorted(scans)
    methods = [method for method in PLOTTED_METHODS if any(maps[label].get(method) for label in classes)]
    shape = (1 + len(methods), 3 * len(classes))
    fig, axes = plt.subplots(*shape, figsize=(1.6 * shape[1], 1.6 * shape[0] + 1), squeeze=False, layout="constrained")
    column_labels = []
    for block, label in enumerate(classes):
        example, image = typical_scan(scans[label])
        n_wrong = sum(row["label"] != row["pred"] for row, _ in scans[label])
        print(
            f"Predicted {LABEL_NAMES[label]}: n = {len(scans[label])} ({n_wrong} misclassified), "
            f"shown on scan {example['case_id']}",
            flush=True,
        )
        limits = np.percentile(image, [1, 99])
        planes = centre_planes(image)
        for column, (plane, name) in enumerate(zip(planes, PLANES)):
            axes[0, 3 * block + column].imshow(plane, cmap="gray", vmin=limits[0], vmax=limits[1], origin="lower")
            column_labels.append(f"Predicted {LABEL_NAMES[label]}\n{name}" if column == 1 else name)
        for row, method in enumerate(methods, start=1):
            if not maps[label].get(method):
                continue
            stretched = display_scale(np.mean(maps[label][method], axis=0))
            for column, (plane, heat) in enumerate(zip(planes, centre_planes(stretched))):
                draw_overlay(axes[row, 3 * block + column], plane, heat, limits, cmap)
    label_grid(axes, column_labels, ["Example scan", *(f"Mean {method}" for method in methods)])
    if methods:
        add_attribution_colorbar(fig, axes, cmap)
    fig.savefig(path)
    plt.close(fig)


def save_nifti(volume: np.ndarray, path: Path, voxel_mm: float) -> None:
    """Write a crop-grid volume as NIfTI for viewing in 3D (e.g. 3D Slicer), axes u, v, n.

    Args:
        volume: Array (u, v, n).
        path: ``.nii.gz`` file to write.
        voxel_mm: Voxel size in mm.
    """
    import SimpleITK as sitk

    image = sitk.GetImageFromArray(np.ascontiguousarray(volume.transpose(2, 1, 0).astype(np.float32)))
    image.SetSpacing((voxel_mm,) * 3)
    sitk.WriteImage(image, str(path))


def add_class_map(
    class_maps: dict[int, dict[str, list[np.ndarray]]], target: int, method: str, attribution: Any
) -> None:
    """Add a map, normalised to a positive sum of 1, to the maps of its predicted class for ``mean_figure``.

    Args:
        class_maps: Class to method to its maps.
        target: Predicted class.
        method: Method name.
        attribution: Map of the crop shape.
    """
    positive = np.clip(np.asarray(attribution, dtype=np.float32), 0, None)
    if positive.sum() > 0:
        class_maps[target][method].append(positive / positive.sum())


def replot(out_dir: Path, valve: str) -> None:
    """Redraw all figures from the saved maps (``maps/*.npz``) without running the model again.

    Args:
        out_dir: Output folder of an earlier run, with ``attention_summary.csv`` and ``maps/``.
        valve: Valve of the run, the prefix of the figure names.
    """
    codes = {name: code for code, name in LABEL_NAMES.items()}
    with open(out_dir / "attention_summary.csv", newline="") as file:
        rows = list(csv.DictReader(file))
    scans_of_class: dict[int, list[tuple[dict[str, Any], np.ndarray]]] = defaultdict(list)
    class_maps: dict[int, dict[str, list[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        saved = np.load(out_dir / "maps" / f"{row['case_id']}.npz")
        crop = saved["image"].astype(np.float32)
        maps = {method: saved[method].astype(np.float32) for method in METHODS if method in saved.files}
        target = codes[row["pred"]]
        scans_of_class[target].append((row, crop))
        for method, attribution in maps.items():
            add_class_map(class_maps, target, method, attribution)
        figure_path = out_dir / "scans" / f"{valve}_{row['case_id']}.png"
        overlay_figure(crop, maps, figure_path)
    mean_figure(scans_of_class, class_maps, out_dir / f"{valve}_mean_maps.png")
    print(f"Redrew {len(rows)} scan figures and the mean maps in {out_dir}", flush=True)


def main(manifest_path: Path, out_dir: Path) -> None:
    """Make the maps, statistics and figures of every scan in the manifest written by ``valve.py attention``.

    Args:
        manifest_path: JSON with ``run_dir``, ``dataset_dir``, ``methods``, ``patch``, ``stride``, ``baseline``,
            ``batch_size``, ``slab_mm``, ``radius_mm``, ``voxel_mm``, ``nifti``, ``valve``, ``title`` and ``scans``
            (each with ``case_id``, ``fold``, ``label`` and ``title``).
        out_dir: Folder for the outputs.
    """
    manifest = json.loads(manifest_path.read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    methods = [method for method in METHODS if method in manifest["methods"]]
    voxel_mm = manifest["voxel_mm"]
    for folder in ("scans", "maps") + (("nifti",) if manifest["nifti"] else ()):
        (out_dir / folder).mkdir(parents=True, exist_ok=True)

    by_fold: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for scan in manifest["scans"]:
        by_fold[scan["fold"]].append(scan)
    rows: list[dict[str, Any]] = []
    scans_of_class: dict[int, list[tuple[dict[str, Any], np.ndarray]]] = defaultdict(list)
    class_maps: dict[int, dict[str, list[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
    regions = None
    done = 0
    for fold, scans in sorted(by_fold.items()):
        print(f"Fold {fold}: loading the model for {len(scans)} scans", flush=True)
        model, dataset = load_fold(Path(manifest["run_dir"]), fold, Path(manifest["dataset_dir"]), device)
        index_of = {case_id: index for index, case_id in enumerate(dataset.case_ids)}
        if not any(hasattr(module, "fused_attn") for module in model.modules()) and set(methods) - {"occlusion"}:
            print("The model is not a ViT; only the occlusion map is made.", flush=True)
            methods = [method for method in methods if method == "occlusion"]
        for scan in scans:
            image = dataset[index_of[scan["case_id"]]][0].unsqueeze(0).to(device)
            p_open = predict(model, image)[0, 1].item()
            target = int(p_open >= 0.5)
            maps: dict[str, np.ndarray] = {}
            if "occlusion" in methods:
                maps["occlusion"] = occlusion(
                    model, image, target, manifest["patch"], manifest["stride"], manifest["baseline"],
                    manifest["batch_size"],
                )  # fmt: skip
            if {"rollout", "gradient"} & set(methods):
                maps.update(
                    {name: value for name, value in attention_maps(model, image, target).items() if name in methods}
                )
            maps = {method: maps[method] for method in methods}
            crop = image[0, 0].float().cpu().numpy()
            if regions is None:
                regions = valve_regions(crop.shape, voxel_mm, manifest["slab_mm"], manifest["radius_mm"])
            row = {
                "case_id": scan["case_id"], "fold": fold, "label": LABEL_NAMES[scan["label"]],
                "pred": LABEL_NAMES[target], "p_open": round(p_open, 4), "title": scan["title"],
            }  # fmt: skip
            for method, attribution in maps.items():
                stats = map_statistics(attribution, regions, voxel_mm)
                row.update({f"{method}_{name}": round(value, 4) for name, value in stats.items()})
                add_class_map(class_maps, target, method, attribution)
            rows.append(row)
            scans_of_class[target].append((row, crop))

            correct = "correct" if row["label"] == row["pred"] else "WRONG"
            figure_path = out_dir / "scans" / f"{manifest['valve']}_{scan['case_id']}.png"
            overlay_figure(crop, maps, figure_path)
            np.savez_compressed(
                out_dir / "maps" / f"{scan['case_id']}.npz",
                image=crop.astype(np.float16), **{method: value.astype(np.float16) for method, value in maps.items()},
            )  # fmt: skip
            if manifest["nifti"]:
                save_nifti(crop, out_dir / "nifti" / f"{scan['case_id']}_crop.nii.gz", voxel_mm)
                for method, attribution in maps.items():
                    save_nifti(attribution, out_dir / "nifti" / f"{scan['case_id']}_{method}.nii.gz", voxel_mm)
            done += 1
            print(f"[{done}/{len(manifest['scans'])}] {scan['case_id']} P(open) {p_open:.3f} {correct}", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    columns = list(dict.fromkeys(key for row in rows for key in row))
    with open(out_dir / "attention_summary.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    mean_figure(scans_of_class, class_maps, out_dir / f"{manifest['valve']}_mean_maps.png")


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 4 and sys.argv[1] == "--replot":
        replot(Path(sys.argv[2]), sys.argv[3])
    elif len(sys.argv) == 3:
        main(Path(sys.argv[1]), Path(sys.argv[2]))
    else:
        sys.exit(__doc__)
