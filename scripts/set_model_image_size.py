"""Copy a YOLO checkpoint with another stored input size.

    python scripts/set_model_image_size.py yolo11n.pt 1280 runs/models/sized/yolo11n-1280.pt

Ultralytics reads the default input size from the checkpoint, so the unchanged
application then runs at that size. The weights are copied as they are. Only
open checkpoints from a source you trust: loading one can run code.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path)
    parser.add_argument("size", type=int, help="longer side of the model input, a multiple of 32")
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args(argv)
    if arguments.size <= 0 or arguments.size % 32:
        parser.error("size must be a positive multiple of 32")
    if arguments.output.exists():
        parser.error(f"{arguments.output} already exists")

    import torch

    checkpoint = torch.load(arguments.source, map_location="cpu", weights_only=False)
    checkpoint["train_args"]["imgsz"] = arguments.size
    model_args = getattr(checkpoint["model"], "args", None)
    if isinstance(model_args, dict):
        model_args["imgsz"] = arguments.size
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, arguments.output)
    print(arguments.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
