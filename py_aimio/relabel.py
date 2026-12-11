from __future__ import annotations

import argparse

from py_aimio import read_image, write_aim


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="aimio-relabel",
        description="relabel an aim image containing a segmentation",
        epilog="Note that this does not check whether in input image contains a segmentation or a greyscale image, it will simply replace the provided target voxel value with the specified new voxel values",
    )
    parser.add_argument("-i", "--input_filename", help="Path to image file")
    parser.add_argument(
        "-t", "--target_values", type=int, nargs="+", help="Voxel value to be replaced"
    )
    parser.add_argument(
        "-n",
        "--new_values",
        type=int,
        nargs="+",
        help="New voxel value to replace original with",
    )

    args = parser.parse_args(argv)

    # Validate arguments before reading image

    if len(args.new_values) < len(args.target_values):
        if len(args.new_values) == 1:
            args.new_values = [args.new_values[0]] * len(args.target_values)
        else:
            print(
                "The number of new values must match the number of replacement values exactly, or be 1"
            )
            return 1

    for v in args.new_values:
        if v > 127:
            print("Replacement values must be between 0 and 127")
            return 1

    arr, meta = read_image(args.input_filename)

    for target, new in zip(args.target_values, args.new_values):
        arr[arr == target] = new

    write_aim(args.input_filename, arr, meta)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
