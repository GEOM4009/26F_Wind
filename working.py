from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import reproject, Resampling
from pyproj import Transformer

# Default project folder
FOLDER = Path(__file__).resolve().parent / "data"
# Prepared input files for each study area
AREAS = {
    "Dawson": {
        "dem": "Dawson_DEM_12km_fixed.tif",
        "landcover": "Dawson_Landcover_12km.tif",
        "roughness": "Dawson_Roughness_12km.tif",
    },
    "Ekati": {
        "dem": "Ekati_DEM_12km_complete.tif",
        "landcover": "Ekati_Landcover_10m.tif",
        "roughness": "Ekati_Roughness_10m.tif"
    }
}

# Preliminary surface roughness lengths (metres)
ROUGHNESS_VALUES = {
    10: 1.0,  # Tree cover
    20: 0.3,  # Shrubland
    30: 0.03,  # Grassland
    40: 0.1,  # Cropland
    50: 0.5,  # Built-up
    60: 0.01,  # Bare / sparse vegetation
    70: 0.002,  # Snow and ice
    80: 0.0002,  # Water
    90: 0.05,  # Wetland
    95: 1.0,  # Mangroves
    100: 0.01,  # Moss and lichen
}


def preprocess_dem(raw_dem, reference_raster, output_dem):
    """
    Reproject a DEM to match a reference raster.

    The reference determines the output CRS, extent,
    resolution and pixel alignment.
    """
    with rasterio.open(raw_dem) as src, rasterio.open(reference_raster) as ref:

        profile = ref.profile.copy()
        profile.update(dtype="float32", nodata=-9999, count=1)

        with rasterio.open(output_dem, "w", **profile) as dst:
            reproject(
                source=rasterio.band(src, 1),
                destination=rasterio.band(dst, 1),
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=src.nodata,
                dst_transform=ref.transform,
                dst_crs=ref.crs,
                dst_nodata=-9999,
                resampling=Resampling.bilinear,
            )

    return Path(output_dem)


def preprocess_landcover(raw_landcover, reference_raster, output_landcover):
    """
    Align categorical landcover data with a reference raster.

    Nearest-neighbour resampling preserves landcover classes.
    """
    with rasterio.open(raw_landcover) as src, rasterio.open(reference_raster) as ref:

        profile = ref.profile.copy()
        profile.update(dtype="uint8", nodata=0, count=1)

        with rasterio.open(output_landcover, "w", **profile) as dst:
            reproject(
                source=rasterio.band(src, 1),
                destination=rasterio.band(dst, 1),
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=src.nodata,
                dst_transform=ref.transform,
                dst_crs=ref.crs,
                dst_nodata=0,
                resampling=Resampling.nearest,
            )

    return Path(output_landcover)


def create_roughness(landcover_path, output_path, roughness_values=None):
    """
    Convert ESA WorldCover classes to surface roughness length.

    Values are preliminary and should be reviewed before
    use in a physical wind model.
    """
    if roughness_values is None:
        roughness_values = ROUGHNESS_VALUES

    with rasterio.open(landcover_path) as src:
        landcover = src.read(1)
        valid = src.read_masks(1) > 0

        roughness = np.full(landcover.shape, -9999, dtype=np.float32)

        for category, value in roughness_values.items():
            roughness[valid & (landcover == category)] = value

        unknown = valid & (roughness == -9999)
        if np.any(unknown):
            classes = np.unique(landcover[unknown])
            raise ValueError(f"Unmapped landcover classes: {classes.tolist()}")

        profile = src.profile.copy()
        profile.update(dtype="float32", nodata=-9999, count=1)

        with rasterio.open(output_path, "w", **profile) as dst:
            dst.write(roughness, 1)

    return Path(output_path)


def validate_inputs(dem_path, landcover_path, roughness_path):
    """
    Check CRS, resolution, dimensions, grid alignment
    and missing pixels for three input rasters.
    """
    paths = {
        "DEM": Path(dem_path),
        "Landcover": Path(landcover_path),
        "Roughness": Path(roughness_path),
    }

    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"{name} not found: {path}")

    results = {}

    with rasterio.open(paths["DEM"]) as dem:
        reference_crs = dem.crs
        reference_shape = dem.shape
        reference_transform = dem.transform
        reference_res = dem.res

        for name, path in paths.items():
            with rasterio.open(path) as src:
                aligned = (
                    src.crs == reference_crs
                    and src.shape == reference_shape
                    and np.allclose(src.res, reference_res, rtol=0, atol=1e-6)
                    and np.allclose(
                        tuple(src.transform),
                        tuple(reference_transform),
                        rtol=0,
                        atol=0.001,
                    )
                )

                missing = int(np.count_nonzero(src.read_masks(1) == 0))

                results[name] = {
                    "aligned": aligned,
                    "missing_pixels": missing,
                    "crs": str(src.crs),
                    "shape": src.shape,
                    "resolution": src.res,
                }

    results["all_aligned"] = all(results[name]["aligned"] for name in paths)

    results["ready"] = results["all_aligned"] and all(
        results[name]["missing_pixels"] == 0 for name in paths
    )

    return results


def validate_area(area_name, folder=FOLDER):
    """
    Validate the prepared inputs for Dawson or Ekati.
    """
    if area_name not in AREAS:
        raise ValueError(f"Unknown area: {area_name}")

    files = AREAS[area_name]

    results = validate_inputs(
        folder / files["dem"], folder / files["landcover"], folder / files["roughness"]
    )

    print(f"\n===== {area_name} =====")

    for name in ["DEM", "Landcover", "Roughness"]:
        info = results[name]
        print(
            f"{name}: "
            f"Alignment={'OK' if info['aligned'] else 'FAIL'}, "
            f"Missing={info['missing_pixels']}"
        )

    print("Overall:", "PASS" if results["ready"] else "FAIL")

    return results


# Function 4: lookup-table generation and user inputs
# (lead author: Andrew Uschenko)

# Wind conditions used to build the lookup table
WIND_SPEEDS = (1, 2, 4, 6, 8, 10, 12, 14)
# 16 directions at 22.5 degrees, rounded for WindNinja
WIND_DIRECTIONS = tuple(round(i * 22.5) for i in range(16))













# Part 4: Andrew


def write_wind_conditions(output_csv):
    """
    Write the table of wind conditions for the lookup table.

    Lead author: Andrew

    Produces 16 directions by 8 speeds (128 rows) with the
    columns combo_id, direction_index, wind_direction_deg
    and wind_speed_ms.
    """
    rows = []
    combo_id = 1
    for direction_index, direction in enumerate(WIND_DIRECTIONS):
        for speed in WIND_SPEEDS:
            rows.append(
                {
                    "combo_id": combo_id,
                    "direction_index": direction_index,
                    "wind_direction_deg": direction,
                    "wind_speed_ms": speed,
                }
            )
            combo_id += 1

    pd.DataFrame(rows).to_csv(output_csv, index=False)

    return Path(output_csv)


def format_lookup_table(sample_csv, output_csv, src_epsg):
    """
    Build the deposition lookup table from a Sample export.

    Lead author: Andrew

    The Sample export is wide, with one velocity and one angle
    column per wind condition. This reshapes it to one row per
    point per (direction, speed), computes relative (ur) and
    inverse-relative (dp) wind speed, and projects X / Y to
    latitude and longitude.

    Output columns: point_ID, Lat, Lon, d, u, dr, ur, dp.
    """
    df = pd.read_csv(sample_csv)
    df.columns = [c.lstrip("\\ufeff") for c in df.columns]

    # Drop any derived flag column (e.g. '..._vel_tif')
    df = df.drop(columns=[c for c in df.columns if c.endswith("_vel_tif")])

    # Stable point identifier
    df.insert(0, "point_ID", range(1, len(df) + 1))

    # Wide to long on the velocity and angle columns
    value_cols = [
        c
        for c in df.columns
        if c.endswith("_Wind_Speed") or c.endswith("_Wind_Direction")
    ]
    long = df.melt(
        id_vars=["point_ID", "X", "Y"],
        value_vars=value_cols,
        var_name="raster",
        value_name="value",
    )

    # Parse direction, speed and variable from the raster name,
    # e.g. '..._fixed_270_6_120m_vel_...' gives 270, 6, vel
    long[["d", "u", "var"]] = long["raster"].str.extract(
        r"_(\d+)_(\d+)_\d+m_(vel|ang)_"
    )
    long = long.dropna(subset=["d", "u", "var"])
    long["d"] = long["d"].astype(int)
    long["u"] = long["u"].astype(int)

    # Long to wide: local speed and direction per point and condition
    wide = long.pivot(
        index=["point_ID", "X", "Y", "d", "u"], columns="var", values="value"
    ).reset_index()
    wide = wide.rename(columns={"vel": "local_speed", "ang": "dr"})

    # Relative and inverse-relative wind speed (Function 3, Teo)
    wide["ur"] = wide["local_speed"] / wide["u"]
    wide["dp"] = 1.0 / wide["ur"].replace(0, np.nan)

    # Project X / Y to WGS84 latitude and longitude
    transformer = Transformer.from_crs(src_epsg, "EPSG:4326", always_xy=True)
    lon, lat = transformer.transform(wide["X"].to_numpy(), wide["Y"].to_numpy())
    wide["Lat"] = lat
    wide["Lon"] = lon

    columns = ["point_ID", "Lat", "Lon", "d", "u", "dr", "ur", "dp"]
    lookup = wide[columns].sort_values(["d", "u", "point_ID"])

    lookup.to_csv(output_csv, index=False)

    return Path(output_csv)


def build_lookup_table(area_name, points_file, output_csv, folder=FOLDER):
    """
    Generate the full AOI lookup table (not yet complete).

    Lead author: Andrew Uschenko.

    Planned workflow, which depends on Function 2 (Ali) and
    Function 3 (Teo):
      1. For each of the 128 wind conditions, run WindNinja to
         get the fine-scale velocity and angle rasters.
      2. Sample every raster at the points of interest to make
         the wide Sample export.
      3. Call format_lookup_table on that export.

    Only step 3 is implemented. Steps 1 and 2 are stubbed below
    because the WindNinja automation (Function 2) is still in
    development, so for now the lookup table is built from a
    pre-exported Sample CSV.
    """
    # TODO (needs Function 2): loop WindNinja over WIND_DIRECTIONS
    # and WIND_SPEEDS, sample the outputs at points_file, then call
    # format_lookup_table on the resulting export.
    raise NotImplementedError(
        "Full 128-run automation pending Function 2 (WindNinja); "
        "use format_lookup_table on a Sample export for now."
    )


if __name__ == "__main__":
    # Function 1 (Sam Q): validate the prepared inputs
    for area in AREAS:
        validate_area(area)

    # Function 4 (Andrew): build the lookup table. Not yet wired to
    # the live pipeline; steps 1 and 2 (run WindNinja for each wind
    # condition, then sample the rasters at the points of interest)
    # are pending Function 2. For now, run format_lookup_table on a
    # Report 2 Sample export:
    #
    # write_wind_conditions(FOLDER / "wind_conditions_input.csv")
    # format_lookup_table(
    #     FOLDER / "Sample_Dawson_export.csv",
    #     FOLDER / "Dawson_LookupTable.csv",
    #     "EPSG:32607"
    # )
