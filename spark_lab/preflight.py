"""Check training dependencies without importing a simulator."""

import importlib.metadata


def training_preflight(device, *, packages=(), require_cuda=False):
    import torch

    versions = {name: importlib.metadata.version(name) for name in packages}
    target = torch.device(device)
    if require_cuda and target.type != "cuda":
        raise ValueError("This training environment requires --device cuda:N")
    if target.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Check the NVIDIA driver and library versions.")
        # Device discovery and allocation can both work when CUDA kernels fail.
        # Reading the result back also catches asynchronous errors on this device.
        try:
            sample = torch.full((32, 32), 0.5, dtype=torch.float32, device=target)
            valid = ((sample @ sample) == 8.0).all().item()
        except RuntimeError as error:
            raise RuntimeError(f"CUDA compute check failed on {target}: {error}") from error
        if not valid:
            raise RuntimeError(f"CUDA compute check returned an incorrect result on {target}")
    else:
        torch.zeros(1, device=target)
    return versions
