"""Install and verify the pinned NVIDIA T4 runtime for AID fine-tuning."""

import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path


TORCH_VERSION = "2.10.0"
TORCHVISION_VERSION = "0.25.0"
MAMBA_VERSION = "2.3.2.post1"
CAUSAL_VERSION = "1.7.0"
PYTHON_VERSIONS = {(3, 10), (3, 11), (3, 12), (3, 13)}


def wheel_url():
    if (sys.platform != "linux" or platform.machine() != "x86_64" or
            sys.version_info[:2] not in PYTHON_VERSIONS):
        raise RuntimeError("The pinned Mamba CUDA wheel requires Linux x86_64 and Python 3.10-3.13")
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    return (f"https://github.com/state-spaces/mamba/releases/download/v{MAMBA_VERSION}/"
            f"mamba_ssm-{MAMBA_VERSION}%2Bcu13torch2.10cxx11abiTRUE-"
            f"{tag}-{tag}-linux_x86_64.whl")


def install(*args):
    subprocess.run([sys.executable, "-m", "pip", "install", *args], check=True)


def main():
    wheel = wheel_url()
    root = Path(__file__).resolve().parent
    install(f"torch=={TORCH_VERSION}", f"torchvision=={TORCHVISION_VERSION}",
            "--index-url", "https://download.pytorch.org/whl/cu130")
    install("-r", str(root / "requirements.txt"))

    import torch
    import torchvision

    if (not torch.__version__.startswith(TORCH_VERSION) or
            not torchvision.__version__.startswith(TORCHVISION_VERSION) or
            not torch.version.cuda or not torch.version.cuda.startswith("13.") or
            not torch._C._GLIBCXX_USE_CXX11_ABI):
        raise RuntimeError("PyTorch build does not match the pinned Mamba CUDA wheel")
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    causal_wheel = (f"https://github.com/Dao-AILab/causal-conv1d/releases/download/v{CAUSAL_VERSION}/"
                    f"causal_conv1d-{CAUSAL_VERSION}%2Bcu13torch2.10cxx11abiTRUE-"
                    f"{tag}-{tag}-linux_x86_64.whl")
    install(causal_wheel)
    install(wheel)
    subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", str(root / "tests"),
                    "-p", "test_vim_cuda.py", "-v"], cwd=root, check=True)
    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("This runtime requires an NVIDIA T4 GPU")
    import selective_scan_cuda  # noqa: F401
    print("Runtime ready:", platform.python_version(), torch.__version__,
          "CUDA", torch.version.cuda,
          "mamba-ssm", version("mamba-ssm"),
          "GPU", torch.cuda.get_device_name(0))


if __name__ == "__main__":
    main()
