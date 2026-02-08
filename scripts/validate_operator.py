#!/usr/bin/env python3
"""
Validate a custom DALI operator against a NumPy reference implementation.

Loads the compiled NaiveHistogram operator, runs it on test images, and
compares the results against a NumPy-based histogram to verify correctness.

Usage:
    python scripts/validate_operator.py --plugin build/libnaivehistogram.so \\
        --images /path/to/images
    python scripts/validate_operator.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def validate_naive_histogram(
    plugin_path: str,
    image_dir: str,
    n_bins: int,
    batch_size: int,
    device_id: int,
) -> bool:
    """Validate the NaiveHistogram operator against a NumPy reference.

    Args:
        plugin_path: Path to the compiled .so file.
        image_dir: Directory containing JPEG images.
        n_bins: Number of histogram bins.
        batch_size: Images per batch.
        device_id: GPU device index.

    Returns:
        True if validation passes for all samples.
    """
    import nvidia.dali.plugin_manager as plugin_manager
    from nvidia.dali import pipeline_def
    from nvidia.dali.types import DALIImageType
    import nvidia.dali.fn as fn
    import numpy as np

    # Load the custom operator plugin
    plugin_manager.load_library(plugin_path)

    # Pipeline that returns both the raw grayscale image and the histogram,
    # so we can compute the reference histogram from the raw pixels.
    @pipeline_def
    def validation_pipeline():
        jpegs, labels = fn.readers.file(
            file_root=image_dir,
            random_shuffle=False,
            name="Reader",
        )
        images = fn.decoders.image(
            jpegs, device="mixed", output_type=DALIImageType.GRAY
        )
        images_gpu = images.gpu()
        histograms = fn.naive_histogram(images_gpu, n_bins=n_bins)
        return images, histograms

    pipe = validation_pipeline(
        batch_size=batch_size,
        num_threads=1,
        device_id=device_id,
    )

    output = pipe.run()
    images_out = output[0].as_cpu()
    histograms_out = output[1].as_cpu().as_array()

    all_passed = True
    for i in range(batch_size):
        image_np = np.array(images_out[i]).flatten().astype(np.uint8)

        # Reference: compute histogram the same way the CUDA kernel does
        reference = np.zeros(n_bins, dtype=np.int32)
        for pixel in image_np:
            reference[pixel % n_bins] += 1

        dali_hist = histograms_out[i]

        if np.array_equal(dali_hist, reference):
            logger.info("  Sample %d: PASS", i)
        else:
            logger.error("  Sample %d: FAIL", i)
            logger.error("    DALI:      %s", dali_hist.tolist())
            logger.error("    Reference: %s", reference.tolist())
            diff_indices = np.where(dali_hist != reference)[0]
            logger.error("    Differs at bins: %s", diff_indices.tolist())
            all_passed = False

    return all_passed


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--plugin",
        type=str,
        required=True,
        help="Path to compiled .so plugin library.",
    )
    parser.add_argument(
        "--images",
        type=str,
        required=True,
        help="Directory containing JPEG images.",
    )
    parser.add_argument(
        "--n-bins",
        type=int,
        default=24,
        help="Number of histogram bins (default: 24).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Images per batch (default: 4).",
    )
    parser.add_argument(
        "--device-id",
        type=int,
        default=0,
        help="GPU device index (default: 0).",
    )
    args = parser.parse_args()

    plugin_path = Path(args.plugin).resolve()
    if not plugin_path.exists():
        logger.error("Plugin not found: %s", plugin_path)
        logger.error("Run 'python scripts/build.py' first.")
        sys.exit(1)

    logger.info("Validating NaiveHistogram operator ...")
    logger.info("  Plugin:     %s", plugin_path)
    logger.info("  Images:     %s", args.images)
    logger.info("  Bins:       %d", args.n_bins)
    logger.info("  Batch size: %d", args.batch_size)

    passed = validate_naive_histogram(
        plugin_path=str(plugin_path),
        image_dir=args.images,
        n_bins=args.n_bins,
        batch_size=args.batch_size,
        device_id=args.device_id,
    )

    if passed:
        logger.info("All samples PASSED validation.")
    else:
        logger.error("Some samples FAILED validation.")
        sys.exit(1)


if __name__ == "__main__":
    main()
