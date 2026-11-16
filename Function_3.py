# -*- coding: utf-8 -*-
"""
"function 3" GEOM 4009 Wind Group Project

Mateo Kwindt 101236755
"""

import os
from osgeo import gdal
import numpy as np
import gc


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


if __name__ == "__main__":
    # Configuration & Inputs
    dem_path = "Dawson_DEM_12km_fixed.tif"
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
    final_lcp = to_lcp(multiband_file)

    # 5. Clean up intermediate temporary files
    print("Cleaning up temporary intermediate files...")
    temp_files = [slope_file, aspect_file, fuel_file, cover_file, multiband_file]
    for temp_file in temp_files:
        if os.path.exists(temp_file):
            os.remove(temp_file)

    print(f"Successfully generated FlamMap landscape file: {final_lcp}")
