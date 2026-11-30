from pathlib import Path
import subprocess
import numpy as np
import pandas as pd
import rasterio
import gc
import os
from rasterio.warp import reproject, Resampling
from pyproj import Transformer
from osgeo import gdal

gdal.UseExceptions()

# Default project folder
FOLDER = Path(__file__).resolve().parent / "data"
print(f"Project directory: {FOLDER}")
# Prepared input files for each study area
AREAS_OF_INTEREST = {
    "Dawson": {
        "dem": "Dawson_DEM_12km_fixed.tif",
        "landcover": "Dawson_Landcover_12km.tif",
        "roughness": "Dawson_Roughness_12km.tif",
    },
    "Ekati": {
        "dem": "Ekati_DEM_12km_complete.tif",
        "landcover": "Ekati_Landcover_10m.tif",
        "roughness": "Ekati_Roughness_10m.tif",
    },
}


def preprocess_dem(raw_dem, reference_raster, output_dem):
    """
    Reproject a DEM to match a reference raster.

    Lead author: Sam Q.

    The reference raster determines the output CRS, extent, resolution and
    pixel alignment. Bilinear resampling is used for the continuous elevation
    values.

    Parameters
    ----------
    raw_dem : str or pathlib.Path
        Path to the source DEM to reproject.
    reference_raster : str or pathlib.Path
        Raster whose CRS, transform, extent and resolution define the output
        grid.
    output_dem : str or pathlib.Path
        Path to write the reprojected DEM.

    Returns
    -------
    pathlib.Path
        Path to the written DEM.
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
    Align categorical land-cover data with a reference raster.

    Lead author: Sam Q.

    Nearest-neighbour resampling is used so the categorical land-cover class
    values are preserved. Not yet tested individually with raw inputs.

    Parameters
    ----------
    raw_landcover : str or pathlib.Path
        Path to the source land-cover raster.
    reference_raster : str or pathlib.Path
        Raster whose CRS, transform, extent and resolution define the output
        grid.
    output_landcover : str or pathlib.Path
        Path to write the aligned land-cover raster.

    Returns
    -------
    pathlib.Path
        Path to the written land-cover raster.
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


def validate_inputs(dem_path, landcover_path, roughness_path):
    """
    Check CRS, resolution, dimensions, grid alignment and missing pixels for
    three input rasters.

    Lead author: Sam Q.

    The DEM defines the reference grid; the land-cover and roughness rasters
    are compared against it.

    Parameters
    ----------
    dem_path : str or pathlib.Path
        Path to the DEM, which defines the reference CRS, shape, transform and
        resolution.
    landcover_path : str or pathlib.Path
        Path to the land-cover raster to check against the DEM.
    roughness_path : str or pathlib.Path
        Path to the roughness raster to check against the DEM.

    Returns
    -------
    dict
        Per-raster results (grid alignment, missing-pixel count, CRS,
        dimensions and resolution), plus the overall alignment and readiness
        flags.

    Raises
    ------
    FileNotFoundError
        If any of the three rasters is missing.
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
    Check grid alignment and missing pixels for a study area's input rasters.

    Lead author: Sam Q.

    Parameters
    ----------
    area_name : str
        Study area name: "Dawson" or "Ekati".
    folder : pathlib.Path, optional
        Folder containing the prepared DEM, land cover, and roughness
        rasters. Defaults to the project's data folder.

    Returns
    -------
    dict
        Validation results for each raster, including grid alignment,
        missing-pixel count, CRS, dimensions, and resolution. Also includes
        the overall alignment and readiness flags.

    Raises
    ------
    ValueError
        If the study area name is unknown.
    FileNotFoundError
        If a required raster is missing.
    """
    if area_name not in AREAS_OF_INTEREST:
        raise ValueError(f"Unknown area: {area_name}")

    files = AREAS_OF_INTEREST[area_name]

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


# Function 2: WindNinja fine-scale wind simulation and sampling
# (lead author: Ali Awde)

# Location of the installed WindNinja command-line executable
WINDNINJA_CLI = Path(r"C:\WindNinja\WindNinja-4.0.0\bin\WindNinja_cli.exe")

print(f"wind ninja: {WINDNINJA_CLI}")


def run_windninja(
    elevation_file,
    direction,
    speed,
    output_path,
    windninja_cli=WINDNINJA_CLI,
    mesh_resolution=120,
    output_height=10,
    vegetation=None,
):
    """
    Run a domain-average WindNinja simulation.

    Lead author: Ali Awde.

    When elevation_file is a landscape (.lcp) file, WindNinja derives gridded
    surface roughness from the terrain; a plain DEM can be used instead by
    passing a vegetation class. The run uses the conservation-of-mass solver
    with a single domain-average wind and writes ascii speed and direction
    grids.

    Parameters
    ----------
    elevation_file : str or pathlib.Path
        Landscape (.lcp) file or plain DEM to run the simulation on.
    direction : int or float
        Input wind direction in degrees.
    speed : int or float
        Input wind speed in metres per second.
    output_path : str or pathlib.Path
        Folder to write the WindNinja outputs to; created if needed.
    windninja_cli : str or pathlib.Path, optional
        Path to the WindNinja command-line executable. Defaults to
        WINDNINJA_CLI.
    mesh_resolution : int, optional
        Mesh resolution in metres. Defaults to 120.
    output_height : int, optional
        Input and output wind height in metres. Defaults to 10.
    vegetation : {"grass", "brush", "trees"} or None, optional
        Uniform vegetation class for a plain DEM. Ignored (and should be None)
        for an .lcp input. Defaults to None.

    Returns
    -------
    tuple of pathlib.Path
        The (velocity, angle) ascii rasters written by WindNinja.

    Raises
    ------
    FileNotFoundError
        If the WindNinja executable is not found.
    RuntimeError
        If WindNinja exits with a non-zero status.
    """
    windninja_cli = Path(windninja_cli)
    if not windninja_cli.is_file():
        raise FileNotFoundError(f"WindNinja executable not found: {windninja_cli}")

    elevation_file = Path(elevation_file)
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    # WindNinja command-line configuration (key = value)
    config = {
        "num_threads": 4,
        "elevation_file": elevation_file,
        "initialization_method": "domainAverageInitialization",
        "input_speed": speed,
        "input_speed_units": "mps",
        "input_direction": direction,
        "input_wind_height": output_height,
        "units_input_wind_height": "m",
        "output_wind_height": output_height,
        "units_output_wind_height": "m",
        "output_speed_units": "mps",
        "mesh_resolution": mesh_resolution,
        "units_mesh_resolution": "m",
        "diurnal_winds": "false",
        "write_ascii_output": "true",
        "write_goog_output": "false",
        "write_shapefile_output": "false",
        "output_path": output_path,
    }
    # Vegetation is only needed for a plain DEM; an .lcp already
    # carries the surface-roughness information.
    if vegetation is not None:
        config["vegetation"] = vegetation

    config_file = output_path / "windninja_run.cfg"
    with open(config_file, "w") as handle:
        for key, value in config.items():
            handle.write(f"{key} = {value}\n")

    result = subprocess.run(
        [str(windninja_cli), str(config_file)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"WindNinja failed (exit {result.returncode}):\n{result.stderr}"
        )

    # WindNinja names outputs after the elevation file, direction,
    # speed and mesh resolution, e.g. '<name>_270_6_120m_vel.asc'.
    tag = f"{int(direction)}_{int(speed)}_{int(mesh_resolution)}m"
    vel_raster = output_path / f"{elevation_file.stem}_{tag}_vel.asc"
    ang_raster = output_path / f"{elevation_file.stem}_{tag}_ang.asc"

    return vel_raster, ang_raster


def sample_wind_at_points(vel_raster, ang_raster, points):
    """
    Sample local wind speed and direction at points of interest.

    Lead author: Ali Awde.

    The ESRI .asc grids carry no CRS of their own, so the point coordinates
    must already match the simulation projection. Relative and inverse-relative
    wind speed are added later when the lookup table is built (Function 4,
    Andrew).

    Parameters
    ----------
    vel_raster : str or pathlib.Path
        WindNinja velocity (speed) ascii grid.
    ang_raster : str or pathlib.Path
        WindNinja angle (direction) ascii grid.
    points : sequence of tuple of float
        (x, y) coordinates in the raster's projected CRS.

    Returns
    -------
    list of dict
        One record per point with keys point_ID, X, Y, local_speed and
        local_dir.

    Raises
    ------
    ValueError
        If a point falls outside the raster extent.
    """
    points = list(points)

    # Read both grids once and index by (row, col) via the inverse
    # affine transform. This is more portable than raster.sample(),
    # which can fail on ESRI .asc grids in some GDAL builds.
    with rasterio.open(vel_raster) as vel:
        speed_grid = vel.read(1)
        inverse = ~vel.transform
    with rasterio.open(ang_raster) as ang:
        direction_grid = ang.read(1)

    rows, cols = speed_grid.shape

    records = []
    for i, (x, y) in enumerate(points, start=1):
        col, row = inverse * (x, y)
        row, col = int(row), int(col)
        if not (0 <= row < rows and 0 <= col < cols):
            raise ValueError(f"Point {(x, y)} falls outside the raster extent")
        records.append(
            {
                "point_ID": i,
                "X": x,
                "Y": y,
                "local_speed": float(speed_grid[row, col]),
                "local_dir": float(direction_grid[row, col]),
            }
        )

    return records


# Function 3: slope, aspect and landscape-file preparation
# (lead author: Teo)


def slope_and_aspect(dem_path):
    """
    Generate slope and aspect rasters from a DEM.

    Lead author: Teo.

    Both are derived from the DEM with gdal.DEMProcessing, with slope in
    degrees, and written as temporary GeoTIFFs.

    Parameters
    ----------
    dem_path : str or pathlib.Path
        Path to the DEM to derive slope and aspect from.

    Returns
    -------
    tuple of str
        The (slope_path, aspect_path) of the two temporary rasters.
    """

    slope_path = "tempSlope.tif"
    aspect_path = "tempAspect.tif"

    # using gdal.DEMProcessing to calculate values from DEM
    gdal.DEMProcessing(slope_path, dem_path, "slope", slopeFormat="degree")
    gdal.DEMProcessing(aspect_path, dem_path, "aspect")

    return slope_path, aspect_path


def fuel_and_canopy_rasters(dem_path, fuel_model_value, canopy_value):
    """
    Generate uniform fuel-model and canopy-cover rasters for a DEM.

    Lead author: Teo.

    Each layer is written as a constant raster matching the DEM's grid and
    georeferencing.

    Parameters
    ----------
    dem_path : str or pathlib.Path
        DEM whose grid and georeferencing the output rasters match.
    fuel_model_value : int
        Anderson 13 fuel model value to fill the fuel-model raster.
    canopy_value : int
        Canopy cover percentage to fill the canopy-cover raster.

    Returns
    -------
    tuple
        (fuel_path, cover_path, width, height), where fuel_path and cover_path
        are the raster paths (str) and width and height are the grid size in
        pixels (int).
    """
    # Extract spatial grid parameters from DEM
    dem_ds = gdal.Open(dem_path)
    geotransform = dem_ds.GetGeoTransform()
    projection = dem_ds.GetProjection()
    width = dem_ds.RasterXSize
    height = dem_ds.RasterYSize
    dem_ds = None  # Close dataset

    driver = gdal.GetDriverByName("GTiff")

    # 1. Create Fuel Model Raster
    fuel_path = "temp_fuel.tif"
    fuel_ds = driver.Create(fuel_path, width, height, 1, gdal.GDT_Int16)
    fuel_ds.SetGeoTransform(geotransform)
    fuel_ds.SetProjection(projection)
    fuel_band = fuel_ds.GetRasterBand(1)
    fuel_band.WriteArray(np.full((height, width), fuel_model_value, dtype=np.int16))
    fuel_band.SetNoDataValue(-9999)
    fuel_ds = None

    # 2. Create Canopy Cover Raster
    cover_path = "temp_cover.tif"
    cover_ds = driver.Create(cover_path, width, height, 1, gdal.GDT_Int16)
    cover_ds.SetGeoTransform(geotransform)
    cover_ds.SetProjection(projection)
    cover_band = cover_ds.GetRasterBand(1)
    cover_band.WriteArray(np.full((height, width), canopy_value, dtype=np.int16))
    cover_band.SetNoDataValue(-9999)
    cover_ds = None

    return fuel_path, cover_path, width, height


def stack_to_tif(
    dem,
    slope,
    aspect,
    fuel_model,
    canopy,
    width,
    height,
    output_tif="temp_multiband.tif",
):
    """
    Stack the terrain layers into a single multi-band GeoTIFF.

    Lead author: Teo.

    The bands are written in the FlamMap order (elevation, slope, aspect, fuel
    model, canopy cover) using the DEM's georeferencing.

    Parameters
    ----------
    dem : str or pathlib.Path
        Elevation raster (band 1) and source of the georeferencing.
    slope : str or pathlib.Path
        Slope raster (band 2).
    aspect : str or pathlib.Path
        Aspect raster (band 3).
    fuel_model : str or pathlib.Path
        Fuel-model raster (band 4).
    canopy : str or pathlib.Path
        Canopy-cover raster (band 5).
    width : int
        Grid width in pixels.
    height : int
        Grid height in pixels.
    output_tif : str, optional
        Path to write the multi-band GeoTIFF. Defaults to "temp_multiband.tif".

    Returns
    -------
    str
        Path to the multi-band GeoTIFF.
    """
    print("Stacking bands into a multi-band GeoTIFF...")
    driver = gdal.GetDriverByName("GTiff")

    # Open DEM to retrieve georeference metadata
    dem_ds = gdal.Open(dem)
    geotransform = dem_ds.GetGeoTransform()
    projection = dem_ds.GetProjection()
    dem_ds = None

    # Strict layer sequence order required for fire modeling
    input_layers = [dem, slope, aspect, fuel_model, canopy]
    descriptions = [
        "Elevation",
        "Slope",
        "Aspect",
        "Fuel Model",
        "Canopy Cover",
    ]

    multiband_ds = driver.Create(
        output_tif, width, height, len(input_layers), gdal.GDT_Int16
    )
    multiband_ds.SetGeoTransform(geotransform)
    multiband_ds.SetProjection(projection)

    for idx, layer_path in enumerate(input_layers, start=1):
        ds = gdal.Open(layer_path)
        band_data = ds.GetRasterBand(1).ReadAsArray().astype(np.int16)
        out_band = multiband_ds.GetRasterBand(idx)
        out_band.WriteArray(band_data)
        out_band.SetDescription(descriptions[idx - 1])
        ds = None

    multiband_ds = None
    return output_tif


def to_lcp(multiband_path, lcp_output="landscape_output.lcp"):
    """
    Convert a multi-band GeoTIFF into a FlamMap LCP file.

    Lead author: Teo.

    Uses GDAL's LCP driver to translate the multi-band GeoTIFF into a landscape
    (.lcp) file.

    Parameters
    ----------
    multiband_path : str or pathlib.Path
        Multi-band GeoTIFF to convert (bands in FlamMap order).
    lcp_output : str, optional
        Path to write the .lcp file. Defaults to "landscape_output.lcp".

    Returns
    -------
    str
        Absolute path to the generated .lcp file.
    """
    print("Converting multi-band GeoTIFF to FlamMap LCP format...")
    multiband_src = gdal.Open(multiband_path)

    lcp_driver = gdal.GetDriverByName("LCP")
    lcp_ds = lcp_driver.CreateCopy(lcp_output, multiband_src)

    multiband_src = None
    lcp_ds = None

    gc.collect()

    return os.path.abspath(lcp_output)


# Function 4: lookup-table generation and user inputs
# (lead author: Andrew)

# Wind conditions used to build the lookup table
WIND_SPEEDS = (1, 2, 4, 6, 8, 10, 12, 14)
# 16 directions at 23 degrees, rounded for WindNinja
WIND_DIRECTIONS = tuple(round(i * 23) for i in range(16))

# Projected CRS of each study area (used to project the sampled
# points back to latitude and longitude for the lookup table)
AREA_EPSG = {
    "Dawson": "EPSG:32607",  # UTM zone 7N
    "Ekati": "EPSG:32612",  # UTM zone 12N
}


def read_points(points_file):
    """
    Read the points of interest for the lookup table.

    Lead author: Andrew Uschenko.

    The CSV columns must be in the study area's projected CRS (the same
    projection as the WindNinja rasters).

    Parameters
    ----------
    points_file : str or pathlib.Path
        CSV file with X and Y columns.

    Returns
    -------
    list of tuple of float
        The (x, y) coordinates.

    Raises
    ------
    ValueError
        If the file does not contain both X and Y columns.
    """
    pts = pd.read_csv(points_file)
    pts.columns = [c.strip().lstrip("﻿") for c in pts.columns]
    if "X" not in pts.columns or "Y" not in pts.columns:
        raise ValueError("points_file must contain X and Y columns")
    return list(zip(pts["X"].astype(float), pts["Y"].astype(float)))


def build_lookup_table(
    area_name,
    output_csv,
    points_file=None,
    points=None,
    elevation_file=None,
    vegetation="grass",
    mesh_resolution=120,
    src_epsg=None,
    directions=WIND_DIRECTIONS,
    speeds=WIND_SPEEDS,
    folder=FOLDER,
    windninja_dir=None,
):
    """
    Generate the full AOI lookup table.

    Lead author: Andrew Uschenko.

    For every wind condition (16 directions by 8 speeds = 128 runs) this runs
    WindNinja (Function 2, Ali), samples the fine-scale velocity and angle
    rasters at the points of interest, then computes relative (ur) and
    inverse-relative (dp) wind speed and projects X / Y to latitude and
    longitude. The output CSV has columns point_ID, Lat, Lon, d, u, dr, ur and
    dp.

    Parameters
    ----------
    area_name : str
        Study area name: "Dawson" or "Ekati".
    output_csv : str or pathlib.Path
        Path to write the lookup-table CSV.
    points_file : str or pathlib.Path, optional
        CSV of X / Y points, used only when points is not given. Defaults to
        None.
    points : sequence of tuple of float, optional
        (x, y) points in the area's projected CRS. Takes precedence over
        points_file. Defaults to None.
    elevation_file : str or pathlib.Path, optional
        Landscape (.lcp) file or DEM to run WindNinja on. Defaults to the study
        area's DEM, in which case vegetation is used.
    vegetation : {"grass", "brush", "trees"}, optional
        Uniform vegetation class for a plain DEM; ignored when elevation_file
        is an .lcp. Defaults to "grass".
    mesh_resolution : int, optional
        WindNinja mesh resolution in metres. Defaults to 120.
    src_epsg : str, optional
        Projected CRS of the points, used to project them to latitude and
        longitude. Defaults to the study area's CRS.
    directions : sequence of int, optional
        Wind directions in degrees. Defaults to WIND_DIRECTIONS; can be
        narrowed for a quick test run.
    speeds : sequence of int, optional
        Wind speeds in metres per second. Defaults to WIND_SPEEDS; can be
        narrowed for a quick test run.
    folder : pathlib.Path, optional
        Project data folder. Defaults to the project's data folder.
    windninja_dir : str or pathlib.Path, optional
        Folder for WindNinja outputs. Defaults to a "windninja_output"
        subfolder of folder.

    Returns
    -------
    pathlib.Path
        Path to the written lookup-table CSV.

    Raises
    ------
    ValueError
        If the study area name is unknown, or if neither points nor
        points_file is given.
    """
    if area_name not in AREAS_OF_INTEREST:
        raise ValueError(f"Unknown area: {area_name}")
    if src_epsg is None:
        src_epsg = AREA_EPSG[area_name]
    if elevation_file is None:
        elevation_file = folder / AREAS_OF_INTEREST[area_name]["dem"]
    if windninja_dir is None:
        windninja_dir = folder / "windninja_output"

    # An .lcp already carries surface roughness, so a vegetation
    # class is only meaningful for a plain DEM.
    if Path(elevation_file).suffix.lower() == ".lcp":
        vegetation = None

    if points is None:
        if points_file is None:
            raise ValueError("build_lookup_table needs either points or points_file")
        points = read_points(points_file)

    # Step 1-2: run WindNinja for each wind condition and sample the
    # fine-scale wind at every point of interest.
    rows = []
    for direction in directions:
        for speed in speeds:
            vel_raster, ang_raster = run_windninja(
                elevation_file,
                direction,
                speed,
                windninja_dir,
                mesh_resolution=mesh_resolution,
                vegetation=vegetation,
            )
            for rec in sample_wind_at_points(vel_raster, ang_raster, points):
                rows.append(
                    {
                        "point_ID": rec["point_ID"],
                        "X": rec["X"],
                        "Y": rec["Y"],
                        "d": direction,
                        "u": speed,
                        "dr": rec["local_dir"],
                        "local_speed": rec["local_speed"],
                    }
                )
    table = pd.DataFrame(rows)

    # Relative and inverse-relative wind speed (deposition proxy)
    table["ur"] = table["local_speed"] / table["u"]
    table["dp"] = 1.0 / table["ur"].replace(0, np.nan)

    # Project X / Y to WGS84 latitude and longitude
    transformer = Transformer.from_crs(src_epsg, "EPSG:4326", always_xy=True)
    lon, lat = transformer.transform(table["X"].to_numpy(), table["Y"].to_numpy())
    table["Lat"] = lat
    table["Lon"] = lon

    columns = ["point_ID", "Lat", "Lon", "d", "u", "dr", "ur", "dp"]
    lookup = table[columns].sort_values(["d", "u", "point_ID"])
    lookup.to_csv(output_csv, index=False)

    return Path(output_csv)


# ---------------------------------------------------------------------------
# Interactive command-line driver (lead author: Andrew Uschenko)
# ---------------------------------------------------------------------------

# Landscape values WindNinja cannot derive from the DEM. These defaults are
# placeholders for Dawson (boreal spruce / mixedwood); the prompt lets the
# user override them for each study area.
DEFAULT_FUEL_MODEL = 10  # Anderson 13 fuel model
DEFAULT_CANOPY_COVER = 35  # percent


def prompt_points():
    """
    Ask the user for points of interest at the command line.

    Lead author: Andrew Uschenko.

    Coordinates are entered as 'lat, lon' in WGS84 (EPSG:4326), one pair per
    line; a blank line ends input. Invalid lines are reported and re-prompted.

    Returns
    -------
    list of tuple of float
        The entered (lat, lon) pairs.
    """
    print("\nEnter points of interest as 'lat, lon' (WGS84 decimal degrees).")
    print("One point per line; press Enter on an empty line to finish.")

    points = []
    while True:
        line = input("  lat, lon > ").strip()
        if not line:
            break
        parts = line.replace(",", " ").split()
        if len(parts) != 2:
            print("    Please enter exactly two numbers: latitude then longitude.")
            continue
        try:
            lat, lon = float(parts[0]), float(parts[1])
        except ValueError:
            print("    Could not read those as numbers; try again.")
            continue
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
            print("    Out of range (lat -90..90, lon -180..180); try again.")
            continue
        points.append((lat, lon))

    return points


def assign_points_to_areas(points_latlon, folder=FOLDER):
    """
    Sort (lat, lon) points into study areas by geographic extent.

    Lead author: Andrew Uschenko.

    Each point is projected into every area's CRS and tested against that area's
    DEM extent.

    Parameters
    ----------
    points_latlon : sequence of tuple of float
        (lat, lon) points in WGS84.
    folder : pathlib.Path, optional
        Folder containing each area's DEM. Defaults to the project's data
        folder.

    Returns
    -------
    tuple
        (assigned, unassigned): assigned maps an area name to a list of (x, y)
        in that area's projected CRS, and unassigned is the list of (lat, lon)
        that fell inside no area.
    """
    # Pre-compute each area's extent and a lat/lon -> projected transformer.
    extents = {}
    for area, files in AREAS_OF_INTEREST.items():
        with rasterio.open(folder / files["dem"]) as src:
            bounds = src.bounds
        transformer = Transformer.from_crs("EPSG:4326", AREA_EPSG[area], always_xy=True)
        extents[area] = (bounds, transformer)

    assigned = {area: [] for area in AREAS_OF_INTEREST}
    unassigned = []

    for lat, lon in points_latlon:
        placed = False
        for area, (bounds, transformer) in extents.items():
            x, y = transformer.transform(lon, lat)
            if bounds.left <= x <= bounds.right and bounds.bottom <= y <= bounds.top:
                assigned[area].append((x, y))
                placed = True
        if not placed:
            unassigned.append((lat, lon))

    return assigned, unassigned


def area_extent_latlon(area, folder=FOLDER):
    """
    Return the WGS84 extent of an area's DEM.

    Lead author: Andrew Uschenko.

    The DEM is in a projected (UTM) CRS; its four corners are reprojected to
    WGS84 and the min/max taken, so the box edges' slight curvature is accounted
    for.

    Parameters
    ----------
    area : str
        Study area name: "Dawson" or "Ekati".
    folder : pathlib.Path, optional
        Folder containing the area's DEM. Defaults to the project's data folder.

    Returns
    -------
    tuple of float
        (lat_min, lat_max, lon_min, lon_max) in decimal degrees.
    """
    with rasterio.open(folder / AREAS_OF_INTEREST[area]["dem"]) as src:
        b = src.bounds
        crs = src.crs
    transformer = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    corners = [
        (b.left, b.bottom),
        (b.left, b.top),
        (b.right, b.bottom),
        (b.right, b.top),
    ]
    lonlat = [transformer.transform(x, y) for x, y in corners]
    lons = [p[0] for p in lonlat]
    lats = [p[1] for p in lonlat]
    return min(lats), max(lats), min(lons), max(lons)


def print_area_extents(folder=FOLDER):
    """
    Show the valid decimal-degree range for each study area.

    Lead author: Andrew Uschenko.

    Prints each area's latitude and longitude bounds so the user knows where
    entered points must fall.

    Parameters
    ----------
    folder : pathlib.Path, optional
        Folder containing each area's DEM. Defaults to the project's data
        folder.

    Returns
    -------
    None
    """
    print("\nStudy-area extents (WGS84 decimal degrees) - points must fall inside:")
    for area in AREAS_OF_INTEREST:
        lat0, lat1, lon0, lon1 = area_extent_latlon(area, folder)
        print(f"  {area}: lat {lat0:.5f} .. {lat1:.5f}, lon {lon0:.5f} .. {lon1:.5f}")


def prompt_int(prompt_text, default):
    """
    Prompt for an integer at the command line.

    Lead author: Andrew Uschenko.

    Re-prompts until a whole number is entered; a blank line accepts the
    default.

    Parameters
    ----------
    prompt_text : str
        Text shown at the input prompt.
    default : int
        Value returned when the user enters a blank line.

    Returns
    -------
    int
        The entered integer, or default if the line was blank.
    """
    while True:
        raw = input(prompt_text).strip()
        if not raw:
            return default
        try:
            return int(raw)
        except ValueError:
            print("    Please enter a whole number (or Enter for the default).")


def prompt_landscape_values(area):
    """
    Ask for the landscape values WindNinja cannot derive from the DEM.

    Lead author: Andrew Uschenko.

    The DEM supplies elevation, slope and aspect. The fuel model (Anderson 13)
    and canopy cover (percent) are not derivable from terrain and must be
    supplied per study area.

    Parameters
    ----------
    area : str
        Study area name, shown in the prompt.

    Returns
    -------
    tuple of int
        The (fuel_model, canopy_cover) values entered (or their defaults).
    """
    print(f"\nLandscape values for {area} (not derived from the DEM):")
    fuel_model = prompt_int(
        f"  Enter an Anderson-13 fuel model value [default={DEFAULT_FUEL_MODEL}]: ",
        DEFAULT_FUEL_MODEL,
    )
    canopy_cover = prompt_int(
        f"  Enter a canopy cover percentage, 0-100 [default={DEFAULT_CANOPY_COVER}]: ",
        DEFAULT_CANOPY_COVER,
    )
    return fuel_model, canopy_cover


def build_landscape(area, fuel_model, canopy_cover, folder=FOLDER):
    """
    Build a FlamMap landscape (.lcp) file for one study area (Function 3).

    Lead author: Teo (slope/aspect/stack/LCP).

    Runs the Function 3 pipeline on the area's DEM: derives slope and aspect,
    generates uniform fuel-model and canopy-cover layers, stacks the five bands
    and converts to .lcp. Temporary rasters are removed afterwards.

    Parameters
    ----------
    area : str
        Study area name: "Dawson" or "Ekati".
    fuel_model : int
        Anderson 13 fuel model value for the fuel-model band.
    canopy_cover : int
        Canopy cover percentage for the canopy-cover band.
    folder : pathlib.Path, optional
        Folder containing the area's DEM and where the .lcp is written. Defaults
        to the project's data folder.

    Returns
    -------
    str
        Absolute path to the generated .lcp file.
    """
    dem_path = str(folder / AREAS_OF_INTEREST[area]["dem"])

    slope_file, aspect_file = slope_and_aspect(dem_path)
    fuel_file, cover_file, grid_width, grid_height = fuel_and_canopy_rasters(
        dem_path, fuel_model, canopy_cover
    )
    multiband_file = stack_to_tif(
        dem=dem_path,
        slope=slope_file,
        aspect=aspect_file,
        fuel_model=fuel_file,
        canopy=cover_file,
        width=grid_width,
        height=grid_height,
    )
    lcp_path = to_lcp(multiband_file, str(folder / f"{area}_landscape.lcp"))

    for temp_file in [slope_file, aspect_file, fuel_file, cover_file, multiband_file]:
        if os.path.exists(temp_file):
            os.remove(temp_file)

    return lcp_path


if __name__ == "__main__":
    # 1. Collect the points of interest interactively (Function 4, Andrew).
    print_area_extents()
    points_latlon = prompt_points()
    if not points_latlon:
        print("No points entered; nothing to calculate.")
        raise SystemExit(0)

    # 2. Sort the points into study areas by geographic extent.
    assigned, unassigned = assign_points_to_areas(points_latlon)

    for lat, lon in unassigned:
        message = f"Point ({lat}, {lon}) is outside every AOI extent - skipped."
        # Common western-hemisphere slip: longitude entered without its minus sign.
        flipped, _ = assign_points_to_areas([(lat, -lon)])
        hit = [a for a, pts in flipped.items() if pts]
        if hit:
            message += f"  (Did you mean lon {-lon}? That lands inside {hit[0]}.)"
        print(message)

    active_areas = [area for area, pts in assigned.items() if pts]
    if not active_areas:
        print("No points fell inside any AOI; nothing to calculate.")
        raise SystemExit(0)

    print("\nPoints per study area:")
    for area in AREAS_OF_INTEREST:
        print(f"  {area}: {len(assigned[area])}")

    # 3. Process only the AOIs that received at least one point.
    for area in active_areas:
        print(f"\n===== Processing {area} =====")

        # Function 1 (Sam Q): sanity-check the prepared inputs, if present.
        try:
            validate_area(area)
        except FileNotFoundError as exc:
            print(f"  Skipping input validation: {exc}")

        # Function 3 (Teo): landscape values the DEM cannot supply, then
        # build this area's .lcp so WindNinja derives gridded roughness.
        fuel_model, canopy_cover = prompt_landscape_values(area)
        lcp_path = build_landscape(area, fuel_model, canopy_cover)
        print(f"  Landscape file: {lcp_path}")

        # Function 4 (Andrew) + Function 2 (Ali): run WindNinja for all
        # 128 wind conditions from the .lcp and build the lookup table.
        output_csv = FOLDER / f"{area}_LookupTable.csv"
        build_lookup_table(
            area,
            output_csv,
            points=assigned[area],
            elevation_file=lcp_path,
            src_epsg=AREA_EPSG[area],
        )
        print(f"  Lookup table written: {output_csv}")

    print("\nDone.")
