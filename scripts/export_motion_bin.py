#!/usr/bin/env python3
"""Export validated 50 Hz G1 references as version 1 little-endian G1M files."""

import argparse
import hashlib
from pathlib import Path
import struct
import sys
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))

from g1_wholebody.motion_reference import load_motion_clips


def export_clip(motion, destination):
    """Write the header and four array blocks, followed by their SHA-256."""
    header = struct.pack("<4sIII", b"G1M\0", 1, motion.num_frames, motion.fps)
    anchor = motion.anchor_id
    arrays = (motion.joint_pos, motion.joint_vel, motion.body_quat_w[:, anchor], motion.body_pos_w[:, anchor])
    payload = header + b"".join(array.numpy().astype("<f4", copy=False).tobytes() for array in arrays)
    digest = hashlib.sha256(payload)
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as output:
        temporary = Path(output.name)
        try:
            output.write(payload)
            output.write(digest.digest())
            output.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--motion", type=Path)
    source.add_argument("--manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="single .g1m path or manifest output directory")
    args = parser.parse_args(argv)
    if args.motion is not None and (args.motion.suffix.lower() != ".npz" or args.out.suffix.lower() != ".g1m"):
        parser.error("--motion requires a .npz input and a .g1m output")
    if args.manifest is not None and args.manifest.suffix.lower() != ".json":
        parser.error("--manifest requires a .json input")
    for name, motion in load_motion_clips(args.manifest or args.motion).items():
        if Path(name).name != name or name in (".", ".."):
            raise ValueError(f"invalid clip filename {name!r}")
        path = args.out / f"{name}.g1m" if args.manifest else args.out
        digest = export_clip(motion, path)
        print(f"{path}  {digest}")


if __name__ == "__main__":
    main()
