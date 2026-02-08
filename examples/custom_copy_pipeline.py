#!/usr/bin/env python3
"""
Example: Using the CustomCopy CPU operator in a DALI pipeline.

This example shows how to load and use a CPU-only custom operator.
The CustomCopy operator simply copies input tensors to output unchanged,
serving as a minimal template for CPU operator development.

Prerequisites:
    - Build the operator: python scripts/build.py
    - Have JPEG images in a directory (or set DALI_EXTRA_PATH)

Usage:
    python examples/custom_copy_pipeline.py --images /path/to/jpeg/dir
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--images",
        type=str,
        default=None,
        help="Directory containing JPEG images.",
    )
    parser.add_argument("--batch-size", type=int, default=2, help="Batch size.")
    args = parser.parse_args()

    # Load the custom operator plugin
    import nvidia.dali.plugin_manager as plugin_manager

    plugin_path = PROJECT_ROOT / "build" / "libcustomcopy.so"
    if not plugin_path.exists():
        print(f"ERROR: Plugin not found at {plugin_path}")
        print("Run 'python scripts/build.py' first.")
        sys.exit(1)

    plugin_manager.load_library(str(plugin_path))
    print(f"Loaded plugin: {plugin_path}")

    # Define pipeline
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
    def copy_pipe():
        jpegs, labels = fn.readers.file(
            file_root=image_dir, random_shuffle=False, name="Reader"
        )
        images = fn.decoders.image(jpegs, device="cpu", output_type=DALIImageType.RGB)
        # The custom_copy operator runs on CPU and copies input to output
        copied = fn.custom_copy(images)
        return images, copied

    pipe = copy_pipe(batch_size=args.batch_size, num_threads=2, device_id=0)
    output = pipe.run()

    originals = output[0].as_cpu()
    copies = output[1].as_cpu()

    for i in range(args.batch_size):
        orig = np.array(originals[i])
        copy = np.array(copies[i])
        match = np.array_equal(orig, copy)
        print(f"Sample {i}: shape={orig.shape}, copy matches original: {match}")


if __name__ == "__main__":
    main()
