"""Command-line interface for py_aimio file conversion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import SimpleITK as sitk
from numpy.typing import NDArray

from py_aimio import read_image

SUPPORTED_INPUT_FILETYPES = [".aim", ".isq"]


def _verify_supported_filetype(
    fname: Path | str, supported_filetypes: list[str]
) -> bool:
    if not isinstance(fname, Path):
        fname = Path(fname)
    return fname.suffix.lower() in supported_filetypes


def _construct_sitk_image_from_array_and_meta(
    arr: NDArray, meta: dict[str, Any]
) -> sitk.Image:

    if meta is None:
        meta = {}

    img = sitk.GetImageFromArray(arr)
    img.SetOrigin(meta.get("origin", [0, 0, 0]))
    img.SetSpacing(meta.get("spacing", [1.0, 1.0, 1.0]))
    img.SetDirection(
        meta.get("direction", [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    )

    return img


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="aimio-conv", description="Convert AIM and ISQ files to nifti files"
    )
    parser.add_argument(
        "-i", "--input_filename", type=Path, help="Input image filename"
    )
    parser.add_argument(
        "-o", "--output_filename", type=Path, help="Output image filename"
    )

    args = parser.parse_args(argv)

    if not _verify_supported_filetype(args.input_filename, SUPPORTED_INPUT_FILETYPES):
        print(
            f"File {args.input_filename.name} is not of a supported input format.\nUse one of {'\n'.join(SUPPORTED_INPUT_FILETYPES)} "
        )
        return 1

    img_arr, meta = read_image(str(args.input_filename))

    sitk_img = _construct_sitk_image_from_array_and_meta(img_arr, meta)

    sitk.WriteImage(sitk_img, args.output_filename)

    output_metadata_file = args.output_filename.with_suffix(".json")
    ## in case the output filetype is .nii.gz
    output_metadata_file = Path(str(output_metadata_file).replace(".nii.json", ".json"))
    with open(output_metadata_file, "w") as f:
        json.dump(meta, f)


if __name__ == "__main__":
    raise SystemExit(main())
