#!/usr/bin/env python3
"""
Test suite for the NaiveHistogram custom DALI operator.

Requires:
    - NVIDIA DALI installed
    - Compiled libnaivehistogram.so (run scripts/build.py first)
    - DALI_EXTRA_PATH environment variable pointing to DALI test data,
      OR a directory of JPEG images passed via --images.

Usage:
    pytest tests/test_naive_histogram.py -v
    python tests/test_naive_histogram.py          # standalone
"""

import os
import sys
from pathlib import Path

import numpy as np

# Allow running from the project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Attempt to locate the compiled plugin
# ---------------------------------------------------------------------------
PLUGIN_CANDIDATES = [
    PROJECT_ROOT / "build" / "libnaivehistogram.so",
    PROJECT_ROOT / "src" / "operators" / "naive_histogram" / "build" / "libnaivehistogram.so",
]

PLUGIN_PATH: str | None = None
for candidate in PLUGIN_CANDIDATES:
    if candidate.exists():
        PLUGIN_PATH = str(candidate)
        break


def _skip_if_no_plugin():
    """Skip the test if the plugin is not compiled."""
    if PLUGIN_PATH is None:
        import pytest
        pytest.skip("libnaivehistogram.so not found — run scripts/build.py first")


def _get_test_images() -> list[str]:
    """Return a list of JPEG file paths for testing."""
    dali_extra = os.environ.get("DALI_EXTRA_PATH")
    if dali_extra:
        return [
            os.path.join(dali_extra, "db/single/jpeg/100/swan-3584559_640.jpg"),
            os.path.join(dali_extra, "db/single/jpeg/113/snail-4368154_1280.jpg"),
        ]
    # Fallback: look for any JPEGs in examples/
    example_dir = PROJECT_ROOT / "examples"
    jpgs = sorted(example_dir.glob("*.jpg")) + sorted(example_dir.glob("*.jpeg"))
    if jpgs:
        return [str(p) for p in jpgs]
    return []


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_histogram_shape():
    """Output shape should be (batch_size, n_bins)."""
    _skip_if_no_plugin()

    from nvidia.dali import pipeline_def
    from nvidia.dali.types import DALIImageType
    import nvidia.dali.fn as fn
    import nvidia.dali.plugin_manager as plugin_manager

    plugin_manager.load_library(PLUGIN_PATH)

    files = _get_test_images()
    if not files:
        import pytest
        pytest.skip("No test images available")

    n_bins = 16
    batch_size = len(files)

    @pipeline_def
    def pipe():
        img, _ = fn.readers.file(files=files)
        img = fn.decoders.image(img, device="mixed", output_type=DALIImageType.GRAY)
        img = img.gpu()
        return fn.naive_histogram(img, n_bins=n_bins)

    p = pipe(batch_size=batch_size, num_threads=1, device_id=0)
    out = p.run()
    arr = out[0].as_cpu().as_array()

    assert arr.shape == (batch_size, n_bins), f"Expected ({batch_size}, {n_bins}), got {arr.shape}"
    assert arr.dtype == np.int32


def test_histogram_pixel_count():
    """Sum of histogram bins must equal the total number of pixels."""
    _skip_if_no_plugin()

    from nvidia.dali import pipeline_def
    from nvidia.dali.types import DALIImageType
    import nvidia.dali.fn as fn
    import nvidia.dali.plugin_manager as plugin_manager

    plugin_manager.load_library(PLUGIN_PATH)

    files = _get_test_images()
    if not files:
        import pytest
        pytest.skip("No test images available")

    n_bins = 24
    batch_size = len(files)

    @pipeline_def
    def pipe():
        img, _ = fn.readers.file(files=files)
        img = fn.decoders.image(img, device="mixed", output_type=DALIImageType.GRAY)
        raw = img.gpu()          # keep raw images to count pixels
        hist = fn.naive_histogram(raw, n_bins=n_bins)
        return img, hist

    p = pipe(batch_size=batch_size, num_threads=1, device_id=0)
    out = p.run()
    images = out[0].as_cpu()
    histograms = out[1].as_cpu().as_array()

    for i in range(batch_size):
        pixel_count = np.array(images[i]).size
        hist_sum = int(np.sum(histograms[i]))
        assert hist_sum == pixel_count, (
            f"Sample {i}: histogram sum {hist_sum} != pixel count {pixel_count}"
        )


def test_histogram_correctness():
    """Histogram must match a NumPy reference implementation."""
    _skip_if_no_plugin()

    from nvidia.dali import pipeline_def
    from nvidia.dali.types import DALIImageType
    import nvidia.dali.fn as fn
    import nvidia.dali.plugin_manager as plugin_manager

    plugin_manager.load_library(PLUGIN_PATH)

    files = _get_test_images()
    if not files:
        import pytest
        pytest.skip("No test images available")

    n_bins = 24
    batch_size = len(files)

    @pipeline_def
    def pipe():
        img, _ = fn.readers.file(files=files)
        img = fn.decoders.image(img, device="mixed", output_type=DALIImageType.GRAY)
        raw = img.gpu()
        hist = fn.naive_histogram(raw, n_bins=n_bins)
        return img, hist

    p = pipe(batch_size=batch_size, num_threads=1, device_id=0)
    out = p.run()
    images = out[0].as_cpu()
    histograms = out[1].as_cpu().as_array()

    for i in range(batch_size):
        pixels = np.array(images[i]).flatten().astype(np.uint8)
        reference = np.zeros(n_bins, dtype=np.int32)
        for px in pixels:
            reference[px % n_bins] += 1

        np.testing.assert_array_equal(
            histograms[i],
            reference,
            err_msg=f"Sample {i}: DALI histogram does not match NumPy reference",
        )


if __name__ == "__main__":
    test_histogram_shape()
    print("test_histogram_shape PASSED")
    test_histogram_pixel_count()
    print("test_histogram_pixel_count PASSED")
    test_histogram_correctness()
    print("test_histogram_correctness PASSED")
    print("All tests PASSED")
