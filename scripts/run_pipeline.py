#!/usr/bin/env python3
"""
Run a DALI pipeline with a custom operator plugin.

Loads a compiled custom operator shared library and executes a DALI pipeline
that uses it. This script demonstrates the end-to-end flow of loading a
plugin and running inference with it.

Usage:
    python scripts/run_pipeline.py --plugin build/libnaivehistogram.so \\
        --images /path/to/images --n-bins 24 --batch-size 4
    python scripts/run_pipeline.py --help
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


def load_plugin(library_path: str) -> None:
    """Load a custom DALI operator shared library.

    Args:
        library_path: Path to the .so file.
    """
    import nvidia.dali.plugin_manager as plugin_manager

    path = Path(library_path).resolve()
    if not path.exists():
        raise FileNotFoundError(
            f"Plugin library not found: {path}\n"
            "Run 'python scripts/build.py' first to compile the operator."
        )
    logger.info("Loading plugin: %s", path)
    plugin_manager.load_library(str(path))
    logger.info("Plugin loaded successfully.")


def run_naive_histogram(
    image_dir: str,
    n_bins: int,
    batch_size: int,
    num_threads: int,
    device_id: int,
) -> None:
    """Run the NaiveHistogram operator on a directory of images.

    Args:
        image_dir: Directory containing JPEG images.
        n_bins: Number of histogram bins.
        batch_size: Images per batch.
        num_threads: CPU worker threads.
        device_id: GPU device index.
    """
    from nvidia.dali import pipeline_def
    from nvidia.dali.types import DALIImageType
    import nvidia.dali.fn as fn
    import numpy as np

    @pipeline_def
    def histogram_pipeline():
        jpegs, labels = fn.readers.file(
            file_root=image_dir,
            random_shuffle=True,
            name="Reader",
        )
        images = fn.decoders.image(
            jpegs, device="mixed", output_type=DALIImageType.GRAY
        )
        images = images.gpu()
        histograms = fn.naive_histogram(images, n_bins=n_bins)
        return histograms

    logger.info(
        "Creating pipeline: batch_size=%d, num_threads=%d, device_id=%d",
        batch_size,
        num_threads,
        device_id,
    )
    pipe = histogram_pipeline(
        batch_size=batch_size,
        num_threads=num_threads,
        device_id=device_id,
    )

    logger.info("Running pipeline ...")
    output = pipe.run()

    histograms = output[0].as_cpu().as_array()
    logger.info("Output shape: %s", histograms.shape)
    logger.info("Output dtype: %s", histograms.dtype)

    for i in range(histograms.shape[0]):
        total_pixels = int(np.sum(histograms[i]))
        logger.info(
            "  Sample %d: total_pixels=%d, histogram=%s",
            i,
            total_pixels,
            histograms[i].tolist(),
        )

    logger.info("Pipeline completed successfully.")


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
        "--num-threads",
        type=int,
        default=4,
        help="CPU worker threads (default: 4).",
    )
    parser.add_argument(
        "--device-id",
        type=int,
        default=0,
        help="GPU device index (default: 0).",
    )
    args = parser.parse_args()

    load_plugin(args.plugin)
    run_naive_histogram(
        image_dir=args.images,
        n_bins=args.n_bins,
        batch_size=args.batch_size,
        num_threads=args.num_threads,
        device_id=args.device_id,
    )


if __name__ == "__main__":
    main()
