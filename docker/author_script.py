"""Run train/evaluate_multi_seeds.py unmodified on a machine without a second GPU.

The policies were saved from cuda:1 and the script calls torch.load() without map_location.
"""
import functools
import pathlib
import runpy

import torch

torch.load = functools.partial(torch.load, map_location="cpu")
SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "train" / "evaluate_multi_seeds.py"
if __name__ == "__main__":
    runpy.run_path(str(SCRIPT), run_name="__main__")
