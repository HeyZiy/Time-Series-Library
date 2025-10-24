import torch
from typing import Tuple, Optional


def count_parameters(model: torch.nn.Module) -> Tuple[int, int, int]:
    """Return (total_params, trainable_params, non_trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable, total - trainable


def param_bytes(num_params: int, dtype: Optional[torch.dtype] = None) -> int:
    """Estimate memory bytes for parameters with given dtype (defaults to float32)."""
    if dtype is None:
        item_size = 4  # float32 as default
    else:
        # torch.tensor([]).element_size() is a safe way to get dtype size
        item_size = torch.tensor([], dtype=dtype).element_size()
    return num_params * item_size


def format_count(n: int) -> str:
    """Human-readable formatting for large integers (K/M/B)."""
    if n >= 1_000_000_000:
        return f"{n / 1_000_000_000:.2f}B"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.2f}K"
    return str(n)


def format_bytes(n_bytes: int) -> str:
    """Human-readable byte size."""
    nb = float(n_bytes)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if nb < 1024:
            return f"{nb:.2f}{unit}"
        nb /= 1024.0
    return f"{nb:.2f}PB"


def print_model_parameters(model: torch.nn.Module, model_name: Optional[str] = None) -> None:
    """Print a concise parameter summary for a model (supports DataParallel/DDP wrappers)."""
    # Unwrap common wrappers to get inner model class name
    inner = model.module if hasattr(model, "module") else model
    name = model_name or inner.__class__.__name__
    # Infer dtype from any parameter/buffer if available
    dtype: Optional[torch.dtype] = None
    try:
        p = next(inner.parameters())
        dtype = p.dtype
    except StopIteration:
        # No parameters, try buffers
        for _b in inner.buffers():
            dtype = _b.dtype
            break

    total, trainable, non_trainable = count_parameters(model)
    total_bytes = param_bytes(total, dtype)
    trainable_bytes = param_bytes(trainable, dtype)

    print(
        f"[Model Params] {name}: total={format_count(total)} "
        f"(trainable={format_count(trainable)}, non-trainable={format_count(non_trainable)})"
    )
    if dtype is not None:
        print(
            f"[Model Memory] dtype={str(dtype).replace('torch.', '')}, "
            f"params_mem≈{format_bytes(total_bytes)} (trainable≈{format_bytes(trainable_bytes)})"
        )
