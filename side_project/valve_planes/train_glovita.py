"""Run ``glovita_train`` with train-time mirroring restricted to chosen axes (by default the valve plane, axes 0 and 1).

GloViTa's ``AugmentationConfig.train_kwargs`` defaults to an empty dict, so its CLI exposes no option for it and
``mirror_axes`` cannot be set from the command line. This wrapper takes the usual ``glovita_train`` arguments plus an
optional ``--mirror_axes 0 1``, sets ``mirror_axes`` in ``train_kwargs`` and starts training. It must run with
GloViTa's Python, from the GloViTa clone. ``valve.py train`` builds and runs this command; to run it by hand:

    cd ~/image_classification
    .venv/bin/python ~/spatio_temporal_myocardinal_changes_ct/side_project/valve_planes/train_glovita.py \
        --mirror_axes 0 1 <glovita_train arguments>

It also replaces GloViTa's checkpoint saving (see ``save_lean_checkpoint``): GloViTa writes the weights plus the AdamW
state of every epoch to its own file and never deletes them, about 8 GB per epoch for the ViT, which fills the disk.

Two more options of this wrapper train fewer weights of the ViT (PRIMUS) encoder: ``--layer_decay 0.75`` multiplies
the learning rate by 0.75 per block towards the input, and ``--freeze_blocks 12`` freezes the patch embedding and the
first 12 blocks. GloViTa's own ``optimizer.layer_wise_lr_decay`` cannot be used: it looks for ``.blocks`` on the
backbone (PRIMUS has ``eva.blocks``) and leaves the classification head out of the optimizer. With either option, or
with ``--optimizer.undecay_norm``, the optimizer is built here (see ``build_valve_optimizer``); the checkpoints keep the
usual format, so inference is unchanged. Both values are added to ``add_log`` and so saved with the run.
"""
from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional

if TYPE_CHECKING:
    import torch
    from glovita.configs.optimizer import OptimizerConfig
    from glovita.configs.root import RootConfig

MIRROR_AXES = [0, 1]
ENCODER_PREFIXES = ("encoder.", "model.")
BLOCK_PATTERN = re.compile(r"(?:^|\.)eva\.blocks\.(\d+)\.")
FINAL_NORM_PATTERN = re.compile(r"(?:^|\.)eva\.norm\.")
UNDECAYED_NAMES = ("pos_embed", "register_tokens")


@dataclass(frozen=True)
class WrapperOptions:
    """Options of this wrapper that ``glovita_train`` does not know.

    Attributes:
        mirror_axes: Axes mirrored during training.
        layer_decay: Learning rate factor per ViT block towards the input; ``None`` for one learning rate.
        freeze_blocks: Number of ViT blocks frozen from the input on, together with the patch embedding.
    """

    mirror_axes: list[int]
    layer_decay: Optional[float] = None
    freeze_blocks: int = 0


def split_mirror_axes(args: list[str]) -> tuple[list[int], list[str]]:
    """Remove ``--mirror_axes a b ...`` from the arguments.

    Args:
        args: Command line arguments, possibly containing ``--mirror_axes`` followed by one or more axis indices.

    Returns:
        Tuple of (mirror axes, remaining arguments). The axes default to ``MIRROR_AXES`` when the option is absent.
    """
    if "--mirror_axes" not in args:
        return list(MIRROR_AXES), list(args)
    start = args.index("--mirror_axes")
    end = start + 1
    while end < len(args) and args[end].isdigit():
        end += 1
    return [int(axis) for axis in args[start + 1 : end]], args[:start] + args[end:]


def pop_option(args: list[str], name: str) -> tuple[Optional[str], list[str]]:
    """Remove an option with one value, e.g. ``--layer_decay 0.75``, from the arguments.

    Args:
        args: Command line arguments.
        name: Option name including the dashes.

    Returns:
        Tuple of (the value or ``None`` when the option is absent, remaining arguments).

    Raises:
        ValueError: If the option has no value.
    """
    if name not in args:
        return None, list(args)
    index = args.index(name)
    if index + 1 >= len(args):
        raise ValueError(f"{name} needs a value")
    return args[index + 1], args[:index] + args[index + 2 :]


def split_wrapper_options(args: list[str]) -> tuple[WrapperOptions, list[str]]:
    """Remove the options of this wrapper (``--mirror_axes``, ``--layer_decay``, ``--freeze_blocks``).

    Args:
        args: ``glovita_train`` arguments plus the wrapper options.

    Returns:
        Tuple of (the wrapper options, the ``glovita_train`` arguments).
    """
    mirror_axes, rest = split_mirror_axes(args)
    layer_decay, rest = pop_option(rest, "--layer_decay")
    freeze_blocks, rest = pop_option(rest, "--freeze_blocks")
    options = WrapperOptions(
        mirror_axes=mirror_axes,
        layer_decay=float(layer_decay) if layer_decay is not None else None,
        freeze_blocks=int(freeze_blocks) if freeze_blocks is not None else 0,
    )
    return options, rest


def build_config(args: list[str]) -> tuple[RootConfig, WrapperOptions]:
    """Parse the ``glovita_train`` arguments, set ``mirror_axes`` in the train augmentation kwargs and log the
    wrapper options in ``add_log``.

    Args:
        args: ``glovita_train`` arguments, optionally with ``--mirror_axes``, ``--layer_decay`` and
            ``--freeze_blocks``.

    Returns:
        Tuple of (the parsed GloViTa root config, the wrapper options).
    """
    from glovita.configs.cli import parse_root_cli
    from glovita.configs.root import RootConfig

    options, glovita_args = split_wrapper_options(args)
    config = parse_root_cli(RootConfig, glovita_args)
    augmentation = config.data.augmentation
    augmentation = augmentation.model_copy(
        update={"train_kwargs": {**augmentation.train_kwargs, "mirror_axes": options.mirror_axes}}
    )
    data = config.data.model_copy(update={"augmentation": augmentation})
    add_log = dict(config.add_log)
    if options.layer_decay is not None:
        add_log["layer_decay"] = options.layer_decay
    if options.freeze_blocks:
        add_log["freeze_blocks"] = options.freeze_blocks
    return config.model_copy(update={"data": data, "add_log": add_log}), options


def parameter_depth(name: str, n_blocks: int) -> int:
    """Depth of a parameter of GloViTa's ``ComposedModel`` with a PRIMUS encoder, counted from the input.

    Args:
        name: Parameter name, e.g. ``encoder.model.eva.blocks.3.attn.qkv.weight``.
        n_blocks: Number of ViT blocks.

    Returns:
        0 for the patch and position embedding, ``i + 1`` for block ``i`` and ``n_blocks + 1`` for the final norm
        and the classification head.
    """
    if not name.startswith(ENCODER_PREFIXES) or FINAL_NORM_PATTERN.search(name):
        return n_blocks + 1
    match = BLOCK_PATTERN.search(name)
    return int(match.group(1)) + 1 if match else 0


def skips_weight_decay(name: str, param: torch.Tensor) -> bool:
    """Whether a parameter is left out of weight decay with ``undecay_norm``.

    These are the 1-D parameters (norm weights, biases and the layer scales of the ViT blocks) and the position
    embedding and register tokens, which only shift or scale the features. GloViTa's own ``undecay_norm`` matches
    names containing ``norm``, ``bias`` or ``bn`` and misses the layer scales and the position embedding.

    Args:
        name: Parameter name.
        param: The parameter.

    Returns:
        True for parameters without weight decay.
    """
    return param.ndim <= 1 or any(part in name for part in UNDECAYED_NAMES)


def vit_depth(model: torch.nn.Module) -> int:
    """Number of blocks of the PRIMUS encoder of a GloViTa model.

    Raises:
        ValueError: If the encoder is not a PRIMUS ViT.
    """
    eva = getattr(getattr(model, "model", None), "eva", None)
    if eva is None:
        raise ValueError("--layer_decay and --freeze_blocks need the ViT (PRIMUS) encoder")
    return len(eva.blocks)


def parameter_groups(
    model: torch.nn.Module,
    lr: float,
    weight_decay: float,
    layer_decay: Optional[float],
    freeze_blocks: int,
    undecay: bool,
) -> list[dict[str, Any]]:
    """Optimizer parameter groups with a learning rate per ViT depth, frozen early blocks and selective weight decay.

    Frozen parameters get ``requires_grad = False``; parameters that were already frozen (e.g. by a PEFT method) are
    skipped.

    Args:
        model: GloViTa model.
        lr: Base learning rate, used for the last block, the final norm and the head.
        weight_decay: Weight decay.
        layer_decay: Learning rate factor per block towards the input (``lr * layer_decay ** (n_blocks + 1 -
            depth)``); ``None`` keeps one learning rate.
        freeze_blocks: Freeze the patch and position embedding and the first ``freeze_blocks`` blocks; 0 for none.
        undecay: Leave the parameters of ``skips_weight_decay`` out of weight decay.

    Returns:
        One ``{"params", "lr", "weight_decay"}`` group per combination of learning rate and weight decay.

    Raises:
        ValueError: If ``freeze_blocks`` is not below the number of blocks.
    """
    n_blocks = vit_depth(model) if layer_decay is not None or freeze_blocks else 0
    if freeze_blocks >= max(n_blocks, 1):
        raise ValueError(f"--freeze_blocks {freeze_blocks} must be below the number of ViT blocks ({n_blocks})")
    groups: dict[tuple[float, float], list[torch.Tensor]] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        depth = parameter_depth(name, n_blocks) if n_blocks else 0
        if freeze_blocks and depth <= freeze_blocks:
            param.requires_grad_(False)
            continue
        scale = layer_decay ** (n_blocks + 1 - depth) if layer_decay is not None else 1.0
        decay = 0.0 if undecay and skips_weight_decay(name, param) else weight_decay
        groups.setdefault((lr * scale, decay), []).append(param)
    return [{"params": params, "lr": rate, "weight_decay": decay} for (rate, decay), params in sorted(groups.items())]


def build_valve_optimizer(
    model: torch.nn.Module,
    config: OptimizerConfig,
    options: WrapperOptions,
    fallback: Callable[[torch.nn.Module, OptimizerConfig], torch.optim.Optimizer],
) -> torch.optim.Optimizer:
    """Replacement for GloViTa's ``build_optimizer`` that applies ``--layer_decay``, ``--freeze_blocks`` and
    ``undecay_norm`` (see ``parameter_groups``).

    Args:
        model: GloViTa model.
        config: GloViTa optimizer config.
        options: Wrapper options.
        fallback: GloViTa's ``build_optimizer``, used when none of the three is set.

    Returns:
        The optimizer.

    Raises:
        ValueError: If the optimizer is not AdamW, the only one ``valve.py`` uses.
    """
    import torch

    if options.layer_decay is None and not options.freeze_blocks and not config.undecay_norm:
        return fallback(model, config)
    if config.name != "AdamW":
        raise ValueError(f"--layer_decay, --freeze_blocks and undecay_norm need AdamW, not {config.name}")
    groups = parameter_groups(
        model, config.lr, config.weight_decay, options.layer_decay, options.freeze_blocks, config.undecay_norm
    )
    n_trainable = sum(param.numel() for group in groups for param in group["params"])
    n_total = sum(param.numel() for param in model.parameters())
    rates = [group["lr"] for group in groups]
    blocks = f" of {vit_depth(model)} ViT blocks" if options.layer_decay is not None or options.freeze_blocks else ""
    print(
        f"valve optimizer: {n_trainable / 1e6:.1f}M of {n_total / 1e6:.1f}M parameters trained, "
        f"{options.freeze_blocks} frozen{blocks}, learning rate {min(rates):.2e} to {max(rates):.2e}, "
        f"{len(groups)} parameter groups",
        flush=True,
    )
    return torch.optim.AdamW(groups, lr=config.lr, weight_decay=config.weight_decay)


def checkpoint_files(epoch: int, n_epochs: int, is_best: bool) -> list[str]:
    """Return the checkpoint files to write after a save request of GloViTa's trainer.

    GloViTa asks for a save with ``is_best=True`` when the validation metric improves and with ``is_best=False`` after
    every epoch. Only ``best.pt`` (used by ``valve.py test``) and the final ``last.pt`` are kept.

    Args:
        epoch: Zero-based epoch of the request.
        n_epochs: Number of epochs of the run.
        is_best: Whether the request comes from an improved validation metric.

    Returns:
        File names to write, possibly none.
    """
    return ["best.pt"] if is_best else ["last.pt"] if epoch == n_epochs - 1 else []


def save_atomically(state: dict[str, Any], path: Path) -> None:
    """Write ``state`` with ``torch.save`` to a temporary file and move it into place, so a failed write (e.g. a full
    disk) never leaves a half-written checkpoint behind."""
    import torch

    temporary = path.with_name(f"{path.name}.tmp")
    try:
        torch.save(state, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_lean_checkpoint(self: Any, model: Any, optimizer: Any, epoch: int, is_best: bool = False) -> None:
    """Replacement for ``Trainer._save_checkpoint`` that keeps only ``best.pt`` and the final ``last.pt``.

    The files hold the epoch, the model weights and the nnFoundation adaptation plan, as GloViTa's own checkpoints do,
    but not the optimizer state, which only matters for resuming a run (``valve.py`` never does) and is twice the size
    of the weights. ``glovita_infer`` reads only the weights and the plan.

    Args:
        self: The GloViTa ``Trainer``.
        model: Model being trained (possibly wrapped by Accelerate).
        optimizer: Optimizer; unused.
        epoch: Zero-based epoch.
        is_best: Whether the validation metric improved.
    """
    files = checkpoint_files(epoch, self.cfg.epochs, is_best)
    if not files:
        return
    checkpoint_dir = Path(self.log_dir) / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    unwrapped = self.accelerator.unwrap_model(model)
    state: dict[str, Any] = {"epoch": epoch, "model": unwrapped.state_dict()}
    adaptation_plan = getattr(getattr(unwrapped, "encoder", None), "adaptation_plan", None)
    if adaptation_plan is not None:
        state["nnssl_adaptation_plan"] = adaptation_plan
    for name in files:
        save_atomically(state, checkpoint_dir / name)


if __name__ == "__main__":
    import functools

    import glovita.cli.train as glovita_train
    from glovita.training.trainer import Trainer

    root_config, wrapper_options = build_config(sys.argv[1:])
    Trainer._save_checkpoint = save_lean_checkpoint
    glovita_train.build_optimizer = functools.partial(
        build_valve_optimizer, options=wrapper_options, fallback=glovita_train.build_optimizer
    )
    glovita_train.main(root_config)
