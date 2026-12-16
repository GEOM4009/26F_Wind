26F_Wind - Wind and Snow-Deposition Downscaling Tool
=====================================================

Wind group: Ali Awde; Andrew Uschenko; Huanan (Sam) Qiao; Teo Kwindt
GEOM 4009A: Custom Geomatics Applications, Carleton University
Overview

--------

This project delivers a command-line tool that downscales coarse wind data
to the local scale over complex terrain and estimates the relative potential
for snow deposition at points chosen by the user. Coarse atmospheric
reanalysis describes wind well at the regional scale, but its cells are too
large to capture the way ridges, valleys and slopes redistribute wind, and
therefore snow, at the scale of a single site. The tool closes that gap by
running the WindNinja fine-scale wind model across a standard set of wind
conditions for each study area and recording the results in a reusable table.

Because the expensive wind simulation is run only once for each area, any
later analysis can read the finished table instead of running the model
again. For every point of interest the tool reports the local wind, the
relative wind speed (ur), and the inverse-relative wind speed (dp = 1 / ur),
which is used here as a simple proxy for snow-deposition potential. The two
study areas used during development are 12 km by 12 km squares centred on
Dawson City, Yukon and the Ekati mine, Northwest Territories.
Repository contents

-------------------

The repository is organised as follows.

  calculate_deposition_updated.py
      The tool itself; a single, self-contained Python script.

  environment.yml
      The conda environment definition (see "Installation and setup").

  README.md
      This file.

  data/
      The prepared input rasters and the files the tool produces. For each
      study area there is a digital elevation model (DEM). Dawson City uses 
      EPSG:32607 (UTM zone 7N) and Ekati uses EPSG:32612 (UTM zone 12N); 
      both grids are 1200 by 1200 cells at 10 m resolution. The landscape 
      files and lookup tables written by the tool, together with the 
      intermediate WindNinja grids in the windninja_output subfolder, also 
      live here.

docs/
      The Sphinx documentation, generated from the source docstrings.
Dependencies

------------

Hardware. The tool is developed and tested on 64-bit Windows 10 and 11.
A full run writes 128 WindNinja grids per study area into the windninja_output
folder, so a few gigabytes of free disk space are recommended. WindNinja is
processor-bound, and a multi-core machine noticeably shortens a complete run.

Software. The tool is written for Python and relies on the scientific Python
and geospatial stack. The key packages, all installed through conda from the
conda-forge channel, are GDAL (which provides the osgeo.gdal bindings and the
landscape-file driver), rasterio (for reading the terrain rasters and the
WindNinja output grids), pyproj (for coordinate transformations between UTM
and latitude/longitude), and NumPy and pandas (for the numerical work and the
assembly of the lookup table). The code is formatted with Black, and the
documentation is built with Sphinx; both are included in the environment for
convenience.

WindNinja is a separate program and is not installed by conda. The tool was
tested against WindNinja version 4.0.0 and expects to find the command-line
executable at:

  C:\WindNinja\WindNinja-4.0.0\bin\WindNinja_cli.exe

If WindNinja is installed in a different location, edit the WINDNINJA_CLI
value near the top of calculate_deposition_updated.py so that it points to
your copy of the executable. FlamMap is not required to run the tool, because
the landscape file is written with GDAL; FlamMap can, however, open the
landscape files that the tool produces.
Installation and setup

----------------------

1. Obtain the code. Clone the repository and move into its folder:
     git clone https://github.com/GEOM4009/26F_Wind.git
     cd 26F_Wind

2. Create the environment. With conda or Miniforge installed, build the
   environment from the supplied definition and then activate it:
     conda env create -f environment.yml
     conda activate wind-deposition

3. Install WindNinja. Download and install the WindNinja command-line tools
   (version 4.0.0) and confirm that the path in the script matches the
   location of the executable, as described under "Dependencies".

4. Confirm the input data. The prepared rasters for each study area must be
   present in the data folder under the names listed above. The three rasters
   for an area must share the same coordinate reference system, resolution and
   extent; the tool checks this automatically before it begins processing.

Running the tool
----------------

Run the script from the repository folder with the environment active:

  python calculate_deposition_updated.py

The tool is interactive and guides the user through a short session. On
startup it prints the valid coordinate range for each study area, then asks
for the points of interest; a typical session looks like this:

  Study-area extents (WGS84 decimal degrees) - points must fall inside:
    Dawson: lat 64.00485 .. 64.11515, lon -139.55886 .. -139.30704
    Ekati: lat 64.66662 .. 64.77527, lon -110.55381 .. -110.29969

  Enter points of interest as 'lat, lon' (WGS84 decimal degrees).
  One point per line; press Enter on an empty line to finish.
    lat, lon > 64.06, -139.43
    lat, lon >

  Points per study area:
    Dawson: 1
    Ekati: 0

  ===== Processing Dawson =====
  Landscape values for Dawson (not derived from the DEM):
    Enter an Anderson-13 fuel model value [default=10]:
    Enter a canopy cover percentage, 0-100 [default=35]:
  Stacking bands into a multi-band GeoTIFF...
  Converting multi-band GeoTIFF to FlamMap LCP format...
    Landscape file: ...\data\Dawson_landscape.lcp
    Lookup table written: ...\data\Dawson_LookupTable.csv

  Done.

Coordinates may be separated by a comma or by a space. Longitudes in both
study areas are negative, so a point entered with a positive longitude will
be reported as falling outside the area, together with a hint to check for a
missing minus sign. Pressing Enter on an empty line finishes the list of
points, and only the areas that receive at least one point are processed.
How the tool works

------------------

A run proceeds through the following steps, each the responsibility of a
different member of the team.

Step 1: Entering points of interest. The tool prints the valid latitude and
longitude range of each study area and asks the user to type points as
"lat, lon" in decimal degrees (WGS84), one per line. Each line is checked,
and the user is re-prompted on any entry that is not a valid pair of numbers.

Step 2: Sorting points to study areas. Each point is projected into the
coordinate system of every area and tested against that area's terrain
extent, so that it is assigned to the correct study area automatically. A
point that falls inside no area is reported and skipped, and an area that
receives no points is not processed.

Step 3: Validating the prepared inputs. For each active area the DEM, the
land-cover raster and the roughness raster are checked for a matching
coordinate reference system, matching dimensions and grid alignment, and for
any missing pixels, so that mismatched inputs are caught before any
processing begins.

Step 4: Building the landscape file. The user is asked for an Anderson-13
fuel model (10 by default) and a canopy-cover percentage (35 by default).
Slope and aspect are derived from the DEM, and the elevation, slope, aspect,
fuel-model and canopy-cover layers are stacked into a single multi-band
GeoTIFF and converted into a FlamMap landscape (.lcp) file, so that WindNinja
can apply a spatially varying surface roughness.

Step 5: Simulating wind with WindNinja. For each of 128 wind conditions,
being 16 wind directions at 23-degree increments combined with 8 wind speeds
(1, 2, 4, 6, 8, 10, 12 and 14 metres per second), WindNinja is run on the
landscape file at a 120 metre mesh resolution and a 10 metre wind height,
producing fine-scale speed and direction grids. The local speed and
direction are then read at each point of interest.

Step 6: Assembling the lookup table. For every point and wind condition the
relative wind speed (ur = local speed divided by input speed) and the
inverse-relative wind speed (dp = 1 / ur) are computed. The points are
projected back to latitude and longitude, and the results are written to the
lookup table. The landscape file is kept so that it can drive further
WindNinja runs at other speeds, directions or resolutions.
Outputs

-------

For every study area that receives at least one point, the tool writes two
files into the data folder.

The first is a landscape file, named <area>_landscape.lcp with an
accompanying .prj file. This is the five-band FlamMap landscape (elevation,
slope, aspect, fuel model and canopy cover), and it can be reused for further
WindNinja runs.

The second, and the main deliverable, is the lookup table, named
<area>_LookupTable.csv. It holds one row for each point under each wind
condition, with the following columns:

  point_ID   identifier of the point of interest
  Lat, Lon   the point in WGS84 decimal degrees
  d          the input wind direction, in degrees
  u          the input wind speed, in metres per second
  dr         the local, terrain-modified wind direction, in degrees
  ur         the relative wind speed, equal to local speed / input speed
  dp         the deposition proxy, equal to 1 / ur

The value dp is relative to the rest of the study area and is not an absolute
rate of deposition. Because every row carries a latitude and longitude, the
table can be loaded directly into QGIS or ArcGIS as an XY layer and displayed
by dp.
Documentation

-------------

The documentation in the docs folder is generated from the source docstrings
with Sphinx, using the autodoc and napoleon extensions. To build the HTML
documentation, move into the docs folder and run the make command:

  cd docs
  make html

On Windows, use make.bat html instead. The finished documentation is written
to docs/_build/html/index.html.
Troubleshooting

---------------

WindNinja executable not found. WindNinja is not installed, or the path in
the script is wrong. Install WindNinja version 4.0.0 and update the
WINDNINJA_CLI value in the script, as described under "Dependencies".

Warnings that GDAL_DATA is not defined. Run the tool from the activated
wind-deposition environment, which sets this variable automatically. Running
with a system Python rather than the conda environment is the usual cause.

A point is reported as outside every study-area extent and skipped. The point
is not inside either area. Check that the entry is in "lat, lon" order rather
than "lon, lat", and that the longitude is negative; the valid ranges are
printed when the tool starts.

Input validation reports a failure. The DEM, land-cover and roughness rasters
for that area do not share the same coordinate reference system, resolution
and extent. Prepare the inputs again so that all three align.

A note on the landscape format. The United States wildland-fire agencies are
transitioning the delivery of landscapes from the .lcp format to GeoTIFF
landscapes (LANDFIRE, 2024). The .lcp format is still accepted by WindNinja,
so the tool continues to use it; a future version could write a GeoTIFF
landscape instead.
Authors

-------

Ali Awde, Huanan (Sam) Qiao, Teo Kwindt and Andrew Uschenko. Questions and
issues can be raised on the project repository at
https://github.com/GEOM4009/26F_Wind/issues.
License

-------

No license file is included yet. Before the repository is made public, add a
LICENSE file containing an open-source licence, for example the MIT License.
