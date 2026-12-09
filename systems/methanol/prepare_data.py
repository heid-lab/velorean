"""Split the methanol-water MD trajectory into training, validation and test blocks.

    python systems/methanol/prepare_data.py data/methanol/methanol_water_300_nvt.h5 --out data/methanol

The source holds 20,000 frames 0.25 ps apart (one methanol and 443 water
molecules, 1335 atoms, 300 K NVT).  Frame ranges, zero-based and half-open:

    train  [400, 12368)    the first 100 ps are equilibration
    val    [12432, 16000)  after a 64-frame gap
    test   [16000, 20000)  the final 1 ns, used only for the paper evaluation

Each block is written in the source's layout, with ``metadata/frame_interval_ps``
set and the source frame range recorded as ``metadata`` attributes.
"""

import argparse
from pathlib import Path

import h5py
import numpy as np

SPLITS = {"train": (400, 12368), "val": (12432, 16000), "test": (16000, 20000)}
FRAME_INTERVAL_PS = 0.25


def slice_h5(source: Path, target: Path, start: int, stop: int) -> None:
    """Copy frames [start, stop) of every frame-axis dataset and everything else unchanged."""
    tmp = target.with_suffix(".tmp.h5")
    with h5py.File(source) as src, h5py.File(tmp, "w") as dst:
        n = len(src["data/positions"])
        if not 0 <= start < stop <= n:
            raise SystemExit(f"{source} has {n} frames, so it cannot give [{start}, {stop})")
        for k, v in src.attrs.items():
            dst.attrs[k] = v
        for name in src:
            if name not in ("data", "steps"):
                src.copy(name, dst)
        for name in ("data", "steps"):
            group = dst.create_group(name)
            for k, v in src[name].attrs.items():
                group.attrs[k] = v
            for key, value in src[name].items():
                if isinstance(value, h5py.Dataset) and value.ndim and value.shape[0] == n:
                    ds = group.create_dataset(key, data=value[start:stop], compression="gzip",
                                              compression_opts=1)
                    for k, v in value.attrs.items():
                        ds.attrs[k] = v
                else:
                    src.copy(value, group, name=key)
        meta = dst.require_group("metadata")
        meta.attrs.update(source_file=source.name, source_start=start, source_stop=stop,
                          frame_interval_ps=FRAME_INTERVAL_PS)
        dst.create_dataset("source_frames", data=np.arange(start, stop))
    tmp.replace(target)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", type=Path)
    p.add_argument("--out", type=Path, default=Path("data/methanol"))
    args = p.parse_args()

    with h5py.File(args.source) as f:
        shape = f["data/positions"].shape
    if shape != (20000, 1335, 3):
        raise SystemExit(f"expected positions of shape (20000, 1335, 3), found {shape}")
    args.out.mkdir(parents=True, exist_ok=True)
    for name, (start, stop) in SPLITS.items():
        target = args.out / f"{name}.h5"
        slice_h5(args.source, target, start, stop)
        print(f"{target}: frames [{start}, {stop})")


if __name__ == "__main__":
    main()
