"""
verify_env_0503.py
Diagnostic script — verifies the Windows training environment for the TFT phase.

Run from the project root:
    python verify_env_0503.py

Per project rules: fails loudly. If any required dependency is missing, or if
torch.cuda is unexpectedly unavailable, the script raises with a clear message
rather than silently degrading to CPU.
"""

from __future__ import annotations
import sys
import platform
import importlib


REQUIRED_PACKAGES = [
    # (import_name, friendly_name, min_version_or_None)
    ("numpy",                "NumPy",               None),
    ("pandas",               "pandas",              None),
    ("sklearn",              "scikit-learn",        None),
    ("xgboost",              "XGBoost",             None),
    ("matplotlib",           "matplotlib",          None),
    ("torch",                "PyTorch",             "2.0"),
    ("pytorch_lightning",    "PyTorch Lightning",   "2.0"),
    ("pytorch_forecasting",  "pytorch-forecasting", None),
]


def _import_or_raise(module_name: str, friendly: str):
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        raise ImportError(
            f"Required package missing: {friendly} (import name '{module_name}'). "
            f"Install it before continuing. Original error: {exc}"
        ) from exc


def main() -> None:
    print("=" * 70)
    print("Environment verification for the BRP/NBI TFT phase")
    print("=" * 70)

    print(f"\nPython     : {sys.version.split()[0]}  ({platform.python_implementation()})")
    print(f"Platform   : {platform.system()} {platform.release()} ({platform.machine()})")

    print("\nPackages:")
    modules = {}
    for import_name, friendly, _min in REQUIRED_PACKAGES:
        mod = _import_or_raise(import_name, friendly)
        version = getattr(mod, "__version__", "unknown")
        print(f"  {friendly:22s}  {version}")
        modules[import_name] = mod

    # --- Torch + CUDA check (hard requirement on Windows) -------------------
    torch = modules["torch"]
    print("\nCUDA:")
    print(f"  torch.cuda.is_available()  : {torch.cuda.is_available()}")
    print(f"  torch.version.cuda         : {torch.version.cuda}")
    print(f"  torch.backends.cudnn.version(): "
          f"{torch.backends.cudnn.version() if torch.cuda.is_available() else 'n/a'}")

    if not torch.cuda.is_available():
        # Per no-silent-error rule, refuse to proceed silently on CPU.
        raise RuntimeError(
            "torch.cuda.is_available() is False. The TFT training phase requires "
            "GPU acceleration on this machine (RTX 4070). Either reinstall torch "
            "with the matching CUDA wheel "
            "(`pip install torch torchvision --index-url "
            "https://download.pytorch.org/whl/cu124`) or fix the driver/runtime "
            "mismatch before continuing. CPU fallback is intentionally NOT enabled."
        )

    n_gpus = torch.cuda.device_count()
    print(f"  device_count               : {n_gpus}")
    for i in range(n_gpus):
        props = torch.cuda.get_device_properties(i)
        total_gb = props.total_memory / (1024 ** 3)
        print(f"  device[{i}]                  : {props.name}  "
              f"({total_gb:.1f} GB, sm_{props.major}{props.minor})")

    # Quick CUDA tensor smoke test
    x = torch.ones((128, 128), device="cuda") * 2.0
    y = (x @ x).sum().item()
    expected = 128 * 128 * 128 * 4.0  # 2 * 2 = 4, summed over 128*128 elements after matmul
    if abs(y - expected) > 1.0:
        raise RuntimeError(
            f"CUDA smoke test failed: expected {expected}, got {y}. "
            "GPU may be in a bad state — restart Python or check driver."
        )
    print(f"  CUDA tensor smoke test     : PASS (matmul sum = {y:.0f})")

    print("\nAll checks passed. Environment is ready for TFT training.")


if __name__ == "__main__":
    main()
