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

# import os

wrkdir = r"C:\Users\teokw\Documents\GEOM4009\4009GroupProject\Repository\26F_Wind\ProjectProgressReport3_20261115.zip\data"  # set current directory to where files are
# os.chdir(wrkdir)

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

    Lead author: Sam Q.
    Not yet tested individually with raw inputs.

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

    Lead author: Sam Q.
    Not yet tested individually with raw inputs.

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

    Lead author: Sam Q.
    Not yet tested individually.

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
    Lead author: Sam Q.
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
    Validate the prepared inputs for Dawson and Ekati.
    Lead author: Sam Q.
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
WINDNINJA_CLI = Path(r"C:\Users\teokw\WindNinja-3.12.0\bin\WindNinja_cli.exe")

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

    elevation_file is a landscape (.lcp) file, so WindNinja derives
    gridded surface roughness from the terrain; a plain DEM can be
    used instead by passing a vegetation class (grass, brush or
    trees). The run uses the conservation-of-mass solver with a
    single domain-average wind (direction in degrees, speed in m/s)
    and writes ascii speed and direction grids.

    Returns the (velocity, angle) rasters as Path objects.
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

    points is a sequence of (x, y) coordinates in the raster's
    projected CRS (the ESRI .asc grids carry no CRS of their own,
    so the coordinates must already match the simulation projection).
    Returns a list of records with the point id, coordinates and the
    sampled local wind speed and direction. Relative and inverse-
    relative wind speed are added later when the lookup table is
    built (Function 4, Andrew).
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

# FlamMap landscape band order: elevation, slope, aspect, fuel
# model (here the surface-roughness layer) and canopy cover.
LANDSCAPE_BANDS = ("elevation", "slope", "aspect", "roughness", "canopy")


def slope_and_aspect(dem_path):
    """
    SUMMARY. Generates a slope and aspect raster and returns both. Derives them from an inputted DEM

    Parameters
    ----------
    dem_path : str
        DESCRIPTION: path to a specified dem

    Returns
    -------
    slope_path : TYPE: str
        DESCRIPTION: string path that contains a calculated slope raster
    aspect_path : TYPE: str
        DESCRIPTION: string path that contains a calculated aspect raster
    """

    slope_path = "tempSlope.tif"
    aspect_path = "tempAspect.tif"

    # print("Creating slope and aspect rasters from DEM")#print statment
    # using gdal.DEMProcessing to calculate values from DEM
    gdal.DEMProcessing(slope_path, dem_path, "slope", slopeFormat="degree")
    gdal.DEMProcessing(aspect_path, dem_path, "aspect")

    return slope_path, aspect_path


def fuel_and_canopy_rasters(dem_path, fuel_model_value, canopy_value):
    """
    Generates fuel model and canopy cover rasters matching the DEM dimensions.
    Returns the file paths, width, and height that will be used to stack into multi-band TIF later.

    Parameters
    ----------
    dem_path : TYPE: str
        DESCRIPTION: path to specified DEM
    fuel_model_value : TYPE: int
        DESCRIPTION: Represents the Anderson 13 fuel model that is best fit for Dawson City (10)
    canopy_value : TYPE: int
        DESCRIPTION: an estimated canopy cover value for the AOI (35%)

    Returns
    -------
    fuel_path : TYPE: str
        DESCRIPTION: path to raster
    cover_path : TYPE: str
        DESCRIPTION: path to raster
    width : TYPE: int
        DESCRIPTION: grid width in pixels
    height : TYPE: int
        DESCRIPTION: grid hieght in pixels
        these are returned in a tuple (fuel_path, cover_path, width, height)
    """
    # print statment optional #print("Generating default Fuel Model and Canopy Cover rasters...")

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
    hieght,
    output_tif="temp_multiband.tif",
):
    """
    Stacks all individual raster layers into a single multi-band GeoTIFF.
    Returns the path to the multi-band temporary GeoTIFF.

    Parameters
    ----------
    dem : TYPE: str
        DESCRIPTION: file path to elevation raster
    slope : TYPE: str
        DESCRIPTION: file path to slope raster
    aspect : TYPE: str
        DESCRIPTION: File path to aspect raster
    fuel_model : TYPE:str
        DESCRIPTION: file path to fuel model raster
    canopy : TYPE: str
        DESCRIPTION: file path to raster
    width : TYPE: int
        DESCRIPTION: grid width in pixels
    hieght : TYPE: int
        DESCRIPTION: grid height in pixels
    output_tif : TYPE, optional
        DESCRIPTION. The default is "temp_multiband.tif".

    Returns
    -------
    outpu_tif
    TYPE: str
        DESCRIPTION: file path to multiband GeoTIFF container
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
        output_tif, width, hieght, len(input_layers), gdal.GDT_Int16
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
    Translates a multi-band GeoTIFF directly into a LCP binary file.
    Returns the path to the final .lcp file.

    Parameters
    ----------
    multiband_path : TYPE: str
        DESCRIPTION: file path to multi-band temporary GeoTIFF file
    lcp_output : TYPE, optional
        DESCRIPTION. The default is "landscape_output.lcp".

    Returns
    -------
    TYPE: str
        DESCRIPTION: the absolute file path to sucessfully generated '.lcp' file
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

    # Relative and inverse-relative wind speed (deposition proxy)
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


def read_points(points_file):
    """
    Read the points of interest for the lookup table.

    Lead author: Andrew Uschenko.

    points_file is a CSV with X and Y columns in the study area's
    projected CRS (the same projection as the WindNinja rasters).
    Returns a list of (x, y) tuples.
    """
    pts = pd.read_csv(points_file)
    pts.columns = [c.strip().lstrip("﻿") for c in pts.columns]
    if "X" not in pts.columns or "Y" not in pts.columns:
        raise ValueError("points_file must contain X and Y columns")
    return list(zip(pts["X"].astype(float), pts["Y"].astype(float)))


def build_lookup_table(
    area_name,
    points_file,
    output_csv,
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

    For every wind condition (16 directions by 8 speeds = 128 runs)
    this runs WindNinja (Function 2, Ali), samples the fine-scale
    velocity and angle rasters at the points of interest, then
    computes relative (ur) and inverse-relative (dp) wind speed.
    X / Y are projected to latitude and longitude.

    elevation_file defaults to the study area's DEM, in which case a
    vegetation class (grass, brush or trees) is used; pass an .lcp
    landscape file instead to carry gridded roughness, and vegetation
    is then ignored. directions and speeds can be narrowed for a
    quick test run.

    Output columns: point_ID, Lat, Lon, d, u, dr, ur, dp.
    """
    print("start of function. \n")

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
        vegetation = final_lcp

    print("gone through primary ifs. \n")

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
        print(f"going through for {direction} \n")

    print("out of the for loop. \n")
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

    print("ready to return. \n")

    return Path(output_csv)


if __name__ == "__main__":
    # Function 1 (Sam Q): validate the prepared inputs
    for area in AREAS_OF_INTEREST:
        validate_area(area)

    # Function 2 (Ali): run WindNinja for one wind condition and sample
    # the fine-scale wind at the points of interest. Requires WindNinja
    # to be installed; coordinates are in the raster CRS (EPSG:32607).
    # A plain DEM needs a vegetation class; an .lcp does not.
    #
    vel, ang = run_windninja(
        FOLDER / "Dawson_DEM_12km_fixed.tif",
        270,
        6,
        FOLDER / "windninja_output",
        vegetation="grass"
    )
    print(sample_wind_at_points(vel, ang, [(576587.0, 7104808.0)]))

    # Function 3 (Teo): derive slope and aspect from the DEM and stack
    # the terrain layers into the landscape file that WindNinja reads
    # (Function 2) in place of a plain DEM.
    #

    dem_path = FOLDER / "Dawson_DEM_12km_fixed.tif"
    # Estimated Canopy cover in AOI (35%)
    default_canopy_cover = 35
    # set default fuel model to 10
    default_fuel_model = 10  # this fuel model best fit for spruce and boreal mixedwood (Most common in Dawson City)

    # 1. Run topographic processing
    slope_file, aspect_file = slope_and_aspect(dem_path)

    # 2. Generate synthetic default layers and capture dimensions
    fuel_file, cover_file, grid_width, grid_height = fuel_and_canopy_rasters(
        dem_path, default_fuel_model, default_canopy_cover
    )

    # 3. Stack all layers into a multi-band container
    multiband_file = stack_to_tif(
        dem=dem_path,
        slope=slope_file,
        aspect=aspect_file,
        fuel_model=fuel_file,
        canopy=cover_file,
        width=grid_width,
        hieght=grid_height,
    )

    # 4. Translate to final FlamMap format
    # final_lcp = to_lcp(multiband_file)
    
    final_lcp = to_lcp(multiband_file, FOLDER / "Dawson_landscape.lcp")
    
    # 5. Clean up intermediate temporary files
    print("Cleaning up temporary intermediate files...")
    temp_files = [slope_file, aspect_file, fuel_file, cover_file, multiband_file]
    for temp_file in temp_files:
        if os.path.exists(temp_file):
            os.remove(temp_file)

    print(f"Successfully generated FlamMap landscape file: {final_lcp}")

    print("landscape file created. ")

    # Function 4 (Andrew): build the full lookup table. This runs
    # WindNinja for all 128 wind conditions (Function 2, Ali) and
    # computes ur / dp. points_file is a CSV of
    # X / Y in the area CRS. Narrow directions/speeds for a quick test.
    #
    build_lookup_table(
        "Dawson",
        FOLDER / "Dawson_points.csv",
        FOLDER / "Dawson_LookupTable.csv",
        elevation_file=final_lcp,
    )
    print("lookup table created. ")

    # Alternative (no WindNinja): build the table from a pre-exported
    # ArcGIS Sample CSV instead of the live pipeline.
    #
    # write_wind_conditions(FOLDER / "wind_conditions_input.csv")
    # format_lookup_table(
    #     FOLDER / "Sample_Dawson_export.csv",
    #     FOLDER / "Dawson_LookupTable.csv",
    #     "EPSG:32607",
    # )
