# Copyright 2026 CNRS
# Authors: Kishanthan Kingston
#
# This work is licensed under the Creative Commons
# Attribution-NonCommercial-ShareAlike 4.0 International License.
# To view a copy of this license, visit
# http://creativecommons.org/licenses/by-nc-sa/4.0/

"""
Precompute a dataset regridded onto the native grid of a reference
dataset, once, and store it as yearly NetCDF files.

Run this once per (dataset_to_regrid_root, reference_grid_dataset_root,
variable) combination, then point main.py at the output directory
with --regridded_dataset_root.

Example
-------
Run the preprocessing for 2m air temperature:

python preprocess.py \
    --dataset_to_regrid_root /data/kkingston/data/ERA5/data_6hourly_t2m \
    --reference_grid_dataset_root /data/kkingston/data/CMIP6/CMIP6_historical/data_6hourly_tas \
    --variable VAR_2T \
    --start_year 1980 \
    --end_year 2014 \
    --output_dir /data/kkingston/data/ERA5_on_IPSL_CMIP_grid/data_6hourly_t2m
"""

import argparse
import gc
import json
from pathlib import Path
import numpy as np

from AID_BC.dataset import ClimateDataset
from IPSL_AID.logger import Logger


def parse_args():
    """
    Parse command-line arguments.

    Returns
    -------
    argparse.Namespace
        Parsed arguments.
    """

    parser = argparse.ArgumentParser(
        description=(
            "Precompute a dataset regridded onto the native grid "
            "of a reference dataset, once, for reuse across "
            "bias-correction runs."
        )
    )

    parser.add_argument(
        "--dataset_to_regrid_root",
        type=str,
        required=True,
        help=("Directory containing yearly NetCDF files of the " "dataset to regrid."),
    )

    parser.add_argument(
        "--reference_grid_dataset_root",
        type=str,
        required=True,
        help=(
            "Directory containing yearly NetCDF files of the "
            "dataset that defines the reference spatial grid."
        ),
    )

    parser.add_argument(
        "--variable",
        type=str,
        default="VAR_2T",
        help="Climate variable name.",
    )

    parser.add_argument(
        "--start_year",
        type=int,
        required=True,
        help="First year to precompute (inclusive).",
    )

    parser.add_argument(
        "--end_year",
        type=int,
        required=True,
        help="Last year to precompute (inclusive).",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory to write precomputed samples_<year>.nc files to.",
    )

    return parser.parse_args()


def build_path(root, year):
    """
    Build the yearly NetCDF path for a data directory.

    Parameters
    ----------
    root : str or pathlib.Path
        Directory containing yearly NetCDF files.
    year : int
        Year used in the ``samples_<year>.nc`` filename.

    Returns
    -------
    str
        Full path to the yearly NetCDF file.
    """
    # All input and output yearly files follow the same naming convention
    return str(Path(root) / f"samples_{year}.nc")


def process_year(
    year,
    dataset_to_regrid_root,
    reference_grid_dataset_root,
    variable_name,
    output_dir,
    logger,
):
    """
    Regrid one year of data onto the reference spatial grid and save it.

    The function loads one file from the dataset to regrid and one file
    from the reference grid dataset, prepares the two datasets with
    AID_BC.dataset.ClimateDataset, regrids the former onto the native
    grid of the latter, and writes the resulting field as a yearly
    NetCDF file.

    Parameters
    ----------
    year : int
        Year to preprocess.
    dataset_to_regrid_root : str or pathlib.Path
        Directory containing yearly files of the dataset to regrid,
        named ``samples_<year>.nc``.
    reference_grid_dataset_root : str or pathlib.Path
        Directory containing yearly files of the dataset that defines
        the reference spatial grid.
    variable_name : str
        Name of the climate variable to preprocess.
    output_dir : str or pathlib.Path
        Directory in which the precomputed regridded dataset file
        is written.
    logger : Logger
        Logger used to report progress, retries, and output paths.

    Returns
    -------
    bool
        ``True`` if the original latitude coordinate of the dataset
        to regrid is descending, otherwise ``False``.
    """

    # Build the input paths for both datasets for the current year
    dataset_to_regrid_path = build_path(
        dataset_to_regrid_root,
        year,
    )

    reference_grid_dataset_path = build_path(
        reference_grid_dataset_root,
        year,
    )

    # ClimateDataset loads both datasets and performs the regridding
    # onto the reference spatial grid
    dataset = ClimateDataset(
        era5_path=dataset_to_regrid_path,
        cmip_path=reference_grid_dataset_path,
        variable_name=variable_name,
        logger=logger,
    )

    (
        regridded_dataset,
        _reference_grid_dataset,
        latitude_descending,
    ) = dataset.prepare_dataset()

    regridded_dataset = regridded_dataset.astype(
        np.float32,
    ).load()

    dataset.close()

    regridded_dataset = regridded_dataset.transpose(
        "time",
        "latitude",
        "longitude",
    )

    output_path = Path(output_dir)
    output_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Write one precomputed regridded dataset file per year
    output_file = output_path / f"samples_{year}.nc"

    logger.info(f"Writing precomputed regridded dataset file:\n{output_file}")

    # Store the DataArray as a one-variable xarray Dataset
    output_dataset = regridded_dataset.to_dataset(
        name=variable_name,
    )

    # Compressed float32 storage to reduce disk usage
    encoding = {
        variable_name: {
            "dtype": "float32",
            "zlib": True,
            "complevel": 4,
        }
    }

    output_dataset.to_netcdf(
        output_file,
        encoding=encoding,
    )

    output_dataset.close()

    # Release large in-memory arrays before processing the next year
    del regridded_dataset
    del output_dataset

    gc.collect()

    # Keep the original latitude orientation of the dataset to regrid
    # in metadata
    return bool(latitude_descending)


def main():
    """
    Run dataset regridding preprocessing for the requested year range.

    The function parses command-line arguments, preprocesses every year,
    verifies that the latitude orientation of the dataset to regrid
    remains consistent across years, and writes a ``metadata.json``
    file describing the generated dataset.

    Raises
    ------
    ValueError
        If the latitude ordering of the dataset to regrid changes
        between processed years.
    """

    args = parse_args()

    logger = Logger()

    logger.info(
        "Precomputing dataset regridded onto the reference grid "
        f"for years {args.start_year}-{args.end_year}, "
        f"variable {args.variable}"
    )

    # Track the latitude orientation of the dataset to regrid
    # detected during the first year
    latitude_descending = None

    # Process and save each year independently to limit memory usage
    for year in range(args.start_year, args.end_year + 1):
        logger.info(f"=== Year {year} ===")

        current_latitude_descending = process_year(
            year=year,
            dataset_to_regrid_root=args.dataset_to_regrid_root,
            reference_grid_dataset_root=args.reference_grid_dataset_root,
            variable_name=args.variable,
            output_dir=args.output_dir,
            logger=logger,
        )

        # Require a consistent latitude orientation across the full period
        if latitude_descending is None:
            latitude_descending = current_latitude_descending
        elif latitude_descending != current_latitude_descending:
            raise ValueError(
                "Latitude ordering of the dataset to regrid changed "
                f"between years (mismatch detected at year {year}). "
                "This would make years inconsistent to use together."
            )

    # Record the preprocessing configuration needed by main.py when it
    # loads the precomputed regridded dataset files
    metadata = {
        "variable_name": args.variable,
        "latitude_descending": latitude_descending,
        "dataset_to_regrid_root": args.dataset_to_regrid_root,
        "reference_grid_dataset_root": args.reference_grid_dataset_root,
        "start_year": args.start_year,
        "end_year": args.end_year,
    }

    # Save metadata next to the yearly NetCDF files
    metadata_path = Path(args.output_dir) / "metadata.json"

    with open(metadata_path, "w") as handle:
        json.dump(metadata, handle, indent=2)

    logger.success("Precomputation complete.\n" f"Metadata written to: {metadata_path}")


if __name__ == "__main__":
    main()
