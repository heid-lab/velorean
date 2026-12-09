"""Write a temporally subsampled copy of a torchsim HDF5 trajectory.

    python scripts/subsample_h5.py in.h5 out.h5 --stride 6

Frame-axis datasets are strided and per-system ones (atomic numbers, masses, a
fixed cell) copied unchanged, so the result loads like the original.  Copying
in blocks bounds memory for any source size.  Groups without a frame axis
(`header`, `metadata`) and their attributes are copied too, so the output is as
self-describing as the source.

Leading frames are dropped before striding.  `--skip` defaults to 20000, the
equilibration length of the Cu(111) trajectory nvt_111.h5, which the file does
not record.
`steps/positions` keeps the original frame index, so the copy records where it
began.  Pass `--skip 0` for a trajectory that needs no trimming.
"""

import argparse
import time
from pathlib import Path

import h5py


def frame_count(src) -> int:
    """Length of the frame axis, which `data/positions` defines."""
    return src["data/positions"].shape[0]


def copy_dataset(src_ds, dst_group, name, stride, n_frames, block, skip):
    """Stride a frame-axis dataset from `skip` on, or copy a per-system one."""
    if src_ds.shape[0] != n_frames:                      # per-system, not per-frame
        dst_group.create_dataset(name, data=src_ds[...])
        return src_ds.shape[0]

    kept = len(range(skip, n_frames, stride))
    shape = (kept, *src_ds.shape[1:])
    # A chunk may not exceed the dataset in any dimension, and the output has
    # fewer frames than the source.
    chunks = src_ds.chunks and tuple(min(c, s) for c, s in zip(src_ds.chunks, shape))
    out = dst_group.create_dataset(
        name, shape=shape, dtype=src_ds.dtype,
        chunks=chunks, compression=src_ds.compression,
        compression_opts=src_ds.compression_opts,
    )
    at = 0
    for start in range(skip, n_frames, block * stride):
        chunk = src_ds[start:min(start + block * stride, n_frames):stride]
        out[at:at + len(chunk)] = chunk
        at += len(chunk)
    return kept


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--stride", type=int, required=True, help="keep every Nth frame")
    p.add_argument("--skip", type=int, default=20000,
                   help="drop this many leading frames (default: nvt_111.h5's equilibration)")
    p.add_argument("--drop-velocities", action="store_true",
                   help="skip data/velocities, about half the bytes (only for models without --predict-velocity)")
    p.add_argument("--block", type=int, default=4096, help="output frames held at once")
    args = p.parse_args()
    if args.stride < 1:
        raise SystemExit("--stride must be at least 1")
    if args.skip < 0:
        raise SystemExit("--skip cannot be negative")
    # A non-positive block makes the copy loop's range empty, which would leave
    # every frame dataset zero-filled and still report success.
    if args.block < 1:
        raise SystemExit("--block must be at least 1")
    if Path(args.dst).exists():
        raise SystemExit(f"refusing to overwrite {args.dst}")

    began = time.time()
    with h5py.File(args.src, "r") as src, h5py.File(args.dst, "w") as dst:
        n_frames = frame_count(src)
        if args.skip >= n_frames:
            raise SystemExit(f"--skip {args.skip} leaves nothing of {n_frames} frames")
        print(f"[subsample] {n_frames} frames -> {len(range(args.skip, n_frames, args.stride))} "
              f"at stride {args.stride}, dropping the first {args.skip}")
        dst.attrs.update(src.attrs)
        for group in src:
            out = dst.create_group(group)
            out.attrs.update(src[group].attrs)          # `metadata` holds the timestep
            for name, ds in src[group].items():
                if args.drop_velocities and name == "velocities":
                    print(f"  {group}/{name:18s} dropped")
                    continue
                kept = copy_dataset(ds, out, name, args.stride, n_frames, args.block, args.skip)
                print(f"  {group}/{name:18s} {str(ds.shape):22s} -> {kept} rows")
            if not len(src[group]):
                kept = {k: v for k, v in out.attrs.items() if not k.isupper()}
                print(f"  {group}/{'':18s} attributes only        -> {kept}")

    size = Path(args.dst).stat().st_size / 1e9
    print(f"[subsample] wrote {args.dst} ({size:.2f} GB) in {time.time() - began:.0f} s")
    with h5py.File(args.dst, "r") as h:           # check that it reads back
        steps = h["steps/positions"]
        spacing = int(steps[1]) - int(steps[0]) if len(steps) > 1 else None
        print(f"[subsample] {h['data/positions'].shape[0]} frames from original frame "
              f"{int(steps[0])}, {spacing} MD steps apart -- pass --md-timestep-fs for ps")


if __name__ == "__main__":
    main()
