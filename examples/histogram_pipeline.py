#!/usr/bin/env python3
"""
Example: Using the NaiveHistogram custom operator in a DALI pipeline.

This example shows the complete flow:
  1. Load the compiled plugin shared library
  2. Define a DALI pipeline that reads images, decodes to grayscale, and
     computes histograms using the custom GPU operator
  3. Run the pipeline and inspect the results

Prerequisites:
    - Build the operator: python scripts/build.py
    - Have JPEG images in a directory (or set DALI_EXTRA_PATH)

Usage:
    python examples/histogram_pipeline.py --images /path/to/jpeg/dir
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

# Ensure the project root is on the path
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--images",
        type=str,
        default=None,
        help="Directory containing JPEG images. Falls back to DALI_EXTRA_PATH.",
    )
    parser.add_argument("--n-bins", type=int, default=24, help="Histogram bins.")
    parser.add_argument("--batch-size", type=int, default=2, help="Batch size.")
    args = parser.parse_args()

    # -----------------------------------------------------------------------
    # Step 1: Load the custom operator plugin
    # -----------------------------------------------------------------------
    import nvidia.dali.plugin_manager as plugin_manager

    plugin_path = PROJECT_ROOT / "build" / "libnaivehistogram.so"
    if not plugin_path.exists():
        print(f"ERROR: Plugin not found at {plugin_path}")
        print("Run 'python scripts/build.py' first.")
        sys.exit(1)

    plugin_manager.load_library(str(plugin_path))
    print(f"Loaded plugin: {plugin_path}")

    # -----------------------------------------------------------------------
    # Step 2: Define the DALI pipeline
    # -----------------------------------------------------------------------
    from nvidia.dali import pipeline_def
    from nvidia.dali.types import DALIImageType
    import nvidia.dali.fn as fn

    image_dir = args.images
    if image_dir is None:
        dali_extra = os.environ.get("DALI_EXTRA_PATH")
        if dali_extra:
            image_dir = os.path.join(dali_extra, "db/single/jpeg")
        else:
            print("ERROR: Provide --images or set DALI_EXTRA_PATH.")
            sys.exit(1)

    @pipeline_def
    def histogram_pipe():
        jpegs, labels = fn.readers.file(
            file_root=image_dir, random_shuffle=True, name="Reader"
        )
        # Decode to grayscale — the histogram operator expects single-channel input
        images = fn.decoders.image(
            jpegs, device="mixed", output_type=DALIImageType.GRAY
        )
        images = images.gpu()
        # Call the custom operator
        histograms = fn.naive_histogram(images, n_bins=args.n_bins)
        return histograms

    # -----------------------------------------------------------------------
    # Step 3: Run the pipeline
    # -----------------------------------------------------------------------
    pipe = histogram_pipe(
        batch_size=args.batch_size, num_threads=2, device_id=0
    )
    output = pipe.run()

    histograms = output[0].as_cpu().as_array()
    print(f"\nHistogram output shape: {histograms.shape}")
    print(f"Histogram dtype:       {histograms.dtype}\n")

    for i in range(histograms.shape[0]):
        total = int(np.sum(histograms[i]))
        print(f"Sample {i}: {total} pixels across {args.n_bins} bins")
        print(f"  {histograms[i].tolist()}\n")


if __name__ == "__main__":
    main()
