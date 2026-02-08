#!/usr/bin/env python3
"""
Build custom DALI operator shared libraries.

This script wraps the CMake build process, automatically detecting the DALI
installation and compiling operator plugins into shared libraries (.so files).

Usage:
    python scripts/build.py
    python scripts/build.py --operator naive_histogram
    python scripts/build.py --operator custom_copy
    python scripts/build.py --cuda-arch "80;90"
    python scripts/build.py --help
"""

import argparse
import logging
import os
import subprocess
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def check_dali_installation() -> bool:
    """Verify that NVIDIA DALI is installed and accessible."""
    try:
        result = subprocess.run(
            [sys.executable, "-c", "import nvidia.dali; print(nvidia.dali.__version__)"],
            capture_output=True,
            text=True,
            check=True,
        )
        logger.info("Found NVIDIA DALI version: %s", result.stdout.strip())
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        logger.error(
            "NVIDIA DALI is not installed. Install it with:\n"
            "  pip install nvidia-dali-cuda120   # for CUDA 12.x\n"
            "  pip install nvidia-dali-cuda110   # for CUDA 11.x"
        )
        return False


def check_cmake() -> bool:
    """Verify that CMake is available."""
    try:
        result = subprocess.run(
            ["cmake", "--version"], capture_output=True, text=True, check=True
        )
        version_line = result.stdout.splitlines()[0]
        logger.info("Found %s", version_line)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        logger.error("CMake is not installed. Install it with: apt install cmake")
        return False


def build_single_operator(operator_name: str, cuda_arch: str) -> Path:
    """Build a single operator from its own CMakeLists.txt.

    Args:
        operator_name: Name of the operator directory under src/operators/.
        cuda_arch: Semicolon-separated list of CUDA architectures.

    Returns:
        Path to the build directory.
    """
    operator_dir = PROJECT_ROOT / "src" / "operators" / operator_name
    if not operator_dir.exists():
        raise FileNotFoundError(f"Operator directory not found: {operator_dir}")

    build_dir = operator_dir / "build"
    build_dir.mkdir(exist_ok=True)

    cmake_args = ["cmake", str(operator_dir)]
    if cuda_arch:
        cmake_args.append(f"-DCMAKE_CUDA_ARCHITECTURES={cuda_arch}")

    logger.info("Configuring %s ...", operator_name)
    subprocess.run(cmake_args, cwd=build_dir, check=True)

    logger.info("Building %s ...", operator_name)
    subprocess.run(
        ["cmake", "--build", ".", "--", f"-j{os.cpu_count() or 1}"],
        cwd=build_dir,
        check=True,
    )

    # List produced .so files
    for so_file in build_dir.glob("*.so"):
        logger.info("Built: %s", so_file)

    return build_dir


def build_all(cuda_arch: str) -> Path:
    """Build all operators using the top-level CMakeLists.txt.

    Args:
        cuda_arch: Semicolon-separated list of CUDA architectures.

    Returns:
        Path to the build directory.
    """
    build_dir = PROJECT_ROOT / "build"
    build_dir.mkdir(exist_ok=True)

    cmake_source = PROJECT_ROOT / "build_system"

    cmake_args = ["cmake", str(cmake_source)]
    if cuda_arch:
        cmake_args.append(f"-DCMAKE_CUDA_ARCHITECTURES={cuda_arch}")

    logger.info("Configuring all operators ...")
    subprocess.run(cmake_args, cwd=build_dir, check=True)

    logger.info("Building all operators ...")
    subprocess.run(
        ["cmake", "--build", ".", "--", f"-j{os.cpu_count() or 1}"],
        cwd=build_dir,
        check=True,
    )

    for so_file in build_dir.glob("*.so"):
        logger.info("Built: %s", so_file)

    return build_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--operator",
        type=str,
        default=None,
        help=(
            "Name of a single operator to build (directory name under "
            "src/operators/). If omitted, all operators are built."
        ),
    )
    parser.add_argument(
        "--cuda-arch",
        type=str,
        default="80;90",
        help='Semicolon-separated CUDA architectures (default: "80;90").',
    )
    args = parser.parse_args()

    if not check_cmake():
        sys.exit(1)
    if not check_dali_installation():
        sys.exit(1)

    if args.operator:
        build_dir = build_single_operator(args.operator, args.cuda_arch)
    else:
        build_dir = build_all(args.cuda_arch)

    logger.info("Build complete. Shared libraries are in: %s", build_dir)


if __name__ == "__main__":
    main()
