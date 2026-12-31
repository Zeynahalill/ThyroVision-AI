"""Verify that the pretrained weights of every encoder can actually be loaded.

Usage:
    python -m training.check_pretrained
    python -m training.check_pretrained --all-variants
    python -m training.check_pretrained --encoder mobilenetv2 --weights path/to/file.pth
"""

from __future__ import annotations

import argparse
import sys

from models.encoders import ENCODERS, PyramidEncoder


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--encoder", choices=sorted(ENCODERS))
    p.add_argument("--all-variants", action="store_true")
    p.add_argument("--weights", help="local weight file (needs --encoder)")
    args = p.parse_args(argv)
    if args.weights and not args.encoder:
        p.error("--weights needs --encoder")

    failed = 0
    for name in [args.encoder] if args.encoder else list(ENCODERS):
        default, allowed = ENCODERS[name]
        for variant in allowed if args.all_variants else (default,):
            try:
                enc = PyramidEncoder(name, variant, pretrained=True, weights_path=args.weights)
                info = enc.weight_info
                print(f"OK     {name:12s} {variant:24s} tag={info['tag']} channels={enc.channels} "
                      f"sha256={info['weights_sha256'][:16]}")
            except Exception as exc:  # report every encoder before failing
                failed += 1
                print(f"FAILED {name:12s} {variant:24s} {type(exc).__name__}: {str(exc).splitlines()[0][:120]}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
