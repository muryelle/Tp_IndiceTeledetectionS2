# Practical Lab – Remote Sensing Indices with Sentinel-2

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Sentinel-2 L2A](https://img.shields.io/badge/Sentinel--2-L2A%20(STAC)-green.svg)](https://planetarycomputer.microsoft.com/)
[![CRS Auto](https://img.shields.io/badge/CRS-Auto%20(EPSG%3A2154%20%2F%20UTM)-orange.svg)](https://epsg.io/2154)

A complete, reproducible practical lab in **optical remote sensing, geomatics, and Python**.  
**Study area:** **Configurable (France, Benin, and worldwide)** — ready to run on any municipality in France, **Benin** (Cotonou, Parakou, Bohicon…), Africa, Europe, or anywhere in the world, as well as on a custom area of interest (vector file or WGS 84 bounding box).

---

## Table of Contents

1. [Learning Objectives](#learning-objectives)
2. [Project Structure](#project-structure)
3. [Theoretical Background](#theoretical-background)
   - [Principles of Passive Optical Remote Sensing](#1-principles-of-passive-optical-remote-sensing)
   - [The Sentinel-2 Sensor (Copernicus / ESA Mission)](#2-the-sentinel-2-sensor-copernicus--esa-mission)
   - [Complete Table of the 13 Sentinel-2 (MSI) Spectral Bands](#3-complete-table-of-the-13-sentinel-2-msi-spectral-bands)
   - [Spatial Resolutions and Role of Spectral Indices](#4-spatial-resolutions-and-role-of-spectral-indices)
4. [Jupyter Notebook Outline](#jupyter-notebook-outline)
5. [Installation and Execution](#installation-and-execution)
6. [Changing the Study Area](#changing-the-study-area)
7. [The 12 Spectral Indices Computed (Theoretical Foundations and Limitations)](#the-12-spectral-indices-computed-theoretical-foundations-and-limitations)
8. [Generated Outputs](#generated-outputs)
9. [Open Data Sources and Teaching Notes](#open-data-sources-and-teaching-notes)

---

## Learning Objectives

By the end of this practical lab, you will be able to:

1. **Automatically acquire Sentinel-2 L2A** satellite imagery via the **STAC** standard (*Microsoft Planetary Computer*, no API key required) along with open administrative boundaries (**IGN Admin Express** in France, **OpenStreetMap Nominatim** internationally, or a custom vector file);
2. **Understand the physical and radiometric role** of spectral indices in optical remote sensing;
3. **Implement a rigorous preprocessing workflow**: Bottom-of-Atmosphere (BOA) surface reflectance calibration (handling the `-1000` radiometric offset for *Processing Baselines* ≥ 04.00), reprojection to an appropriate metric coordinate reference system (`EPSG:2154` in France, local WGS 84 UTM zone elsewhere), bilinear resampling of 20 m bands (`B05`, `B11`, `B12`) to 10 m, clipping to the study area, and RGB/CIR visual quality control;
4. **Compute and interpret 12 spectral indices** covering vegetation, water, moisture, soils, built-up surfaces, and burned areas;
5. **Compare indices spatially and quantitatively** (summary table, descriptive statistics, `3 × 4` comparison grid, median spectral profiles across 4 representative land-cover types, and exploratory multi-index threshold classification);
6. **Produce and export results ready for a scientific report or GIS** (`Float32` GeoTIFFs, high-resolution PNG figures, and UTF-8 CSV tables).

---

## Project Structure

The directory tree below is created automatically when running **Section 1.2** of the notebook (or via `python -m scripts.run_all`) to ensure **full reproducibility** on any operating system (Windows, macOS, or Linux):

```text
Tp_IndiceTeledetectionS2/
├── Tp_IndiceTeledetectionS2.ipynb     # Complete educational Jupyter notebook (57 cells: 31 Markdown + 26 Code)
├── README.md                          # Documentation, project structure, and theoretical background
├── config.yaml                        # Centralized configuration (area, paths, STAC, bands, thresholds, Dask)
├── requirements.txt                   # Explicit pip dependencies
├── environment.yml                    # Reproducible Conda environment (recommended)
├── scripts/
│   ├── __init__.py                    # PROJ/GDAL setup + public API (`download_data`, `preprocess_images`, ...)
│   ├── config.py                      # Configuration loading (`config.yaml`) and multi-zone path management (`get_zone_paths`)
│   ├── logging_utils.py               # Centralized structured logging
│   ├── download_data.py               # Municipality/AOI download (IGN/OSM/vector/BBOX) & Sentinel-2 COG download
│   ├── preprocessing.py               # BOA calibration, automatic metric CRS, 10 m resampling, clipping, QC
│   ├── indices.py                     # 12 indices (NumPy & Dask/xarray chunked), stats, auto site detection & profiles
│   ├── visualization.py               # Matplotlib maps (RGB/CIR, 12 indices + histograms, 3×4 grid, territorial, thresholding)
│   ├── export_outputs.py              # Float32 GeoTIFF and UTF-8 CSV exports
│   └── run_all.py                     # Modular CLI orchestrator (`download`, `preprocess`, `compute_indices`, `visualize`, `export`)
├── data/
│   ├── vector/                        # Projected vector boundaries (.gpkg)
│   ├── raw/                           # Windowed raw Sentinel-2 bands (10 m / 20 m) + STAC JSON metadata
│   └── processed/                     # Preprocessed multi-band stacks (7 bands, 10 m, Float32, target CRS)
└── outputs/
    ├── indices_geotiff/               # 12 GeoTIFF rasters (Float32, target CRS, DEFLATE compression)
    ├── figures/                       # 16 high-resolution PNG figures (15 via CLI + threshold map in the notebook)
    └── stats/                         # 2 UTF-8 CSV tables: descriptive statistics and territorial profiles
```

> **💡 Key Takeaway — Scientific Reproducibility Best Practice**  
> Never hardcode machine-specific absolute paths (`C:\Users\...\`). Always use portable relative paths with `pathlib.Path` and strictly separate **raw data** (`data/raw/`), **preprocessed data** (`data/processed/`), and **exported results** (`outputs/`).

---

## Theoretical Background

### 1. Principles of Passive Optical Remote Sensing

**Passive optical remote sensing** measures solar radiation reflected by the Earth's surface across the **Visible (VIS: 400–700 nm)**, **Near-Infrared (NIR: 700–1300 nm)**, and **Short-Wave Infrared (SWIR: 1300–2500 nm)** spectral domains.

Each land-cover type (chlorophyll-rich vegetation, water, bare soil, mineral built-up surfaces, dry crop residues) exhibits a characteristic **spectral signature**, expressed as **surface reflectance** $\rho(\lambda) \in [0, 1]$, defined as the ratio of reflected radiant flux to incident radiant flux at wavelength $\lambda$.

```text
Reflectance ρ(λ)
 0.6 |                                 /‾‾‾‾‾\                     Bare soil / Dry built-up
 0.5 |                                /       \        /‾‾‾\       ..................
 0.4 |                               /   NIR   \      /SWIR1\      Healthy vegetation
 0.3 |                 Vegetation   / (plateau) \    /       \     ------------------
 0.2 |         Peak   /  Red-Edge  /  cell wall  \  /  Leaf   \    Water
 0.1 |   Blue  Green /  Chl. abs. /               \/  water    \   ==================
 0.0 |____/\____/\_____/‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾\____ λ (nm)
     400  490  560  665  705     842             1610        2190
          B02  B03  B04  B05     B08             B11         B12
          |<--- VIS --->|RE |<-- NIR -->|       |<----- SWIR ----->|
```

* **Active vegetation**: strong absorption in the **Blue (B02)** and especially **Red (B04)** by chlorophyll pigments (*chlorophylls a and b*), a slight peak in the **Green (B03)**, a steep transition in the **Red Edge (B05–B07)**, and very high reflectance in the **NIR (B08)** caused by multiple scattering within the spongy mesophyll. In the **SWIR (B11–B12)**, liquid water in leaves strongly absorbs radiation.
* **Clear water**: low reflectance in the visible range (relative maximum in the blue/green depending on turbidity) and **near-total absorption in the NIR and SWIR** ($\rho_{\text{NIR}} \approx 0$).
* **Bare soils and built-up (mineral) surfaces**: reflectance increases steadily from the visible toward **SWIR1 (B11)** without a sharp jump between Red and NIR.

### 2. The Sentinel-2 Sensor (Copernicus / ESA Mission)

The **Sentinel-2** mission of the European **Copernicus** program (ESA) consists of a constellation of sun-synchronous optical satellites (**Sentinel-2A**, **Sentinel-2B**, and **Sentinel-2C**, launched in 2024 to replace S2A) carrying the **MSI** (*MultiSpectral Instrument*) sensor:

* **Swath width**: 290 km;
* **Temporal resolution (revisit time)**: ~5 days at the equator (2–3 days at mid-latitudes thanks to orbital overlap);
* **Radiometric resolution**: 12-bit quantization (stored as 16-bit unsigned integers `uint16`);
* **Product levels**:
  * **Level-1C (L1C)**: Top-of-Atmosphere (**TOA**) reflectance, orthorectified in UTM projection;
  * **Level-2A (L2A)**: Bottom-of-Atmosphere (**BOA**) surface reflectance, corrected for atmospheric effects (Rayleigh scattering, aerosols, water vapor) via the **Sen2Cor** processor. **Level-2A is essential for rigorous computation of spectral indices.**

### 3. Complete Table of the 13 Sentinel-2 (MSI) Spectral Bands

| Band | Name | Central Wavelength (Bandwidth) | Spatial Resolution | Main Role |
| :---: | :--- | :---: | :---: | :--- |
| **B01** | Coastal Aerosol | 443 nm (20 nm) | 60 m | Coastal aerosols, atmospheric correction |
| **B02** | **Blue** | **490 nm (65 nm)** | **10 m** | Coastal bathymetry, soil/vegetation, atmospheric correction (EVI, ARVI) |
| **B03** | **Green** | **560 nm (35 nm)** | **10 m** | Chlorophyll reflectance peak, water (GNDVI, NDWI) |
| **B04** | **Red** | **665 nm (30 nm)** | **10 m** | Maximum chlorophyll absorption (NDVI, SAVI, EVI, MSAVI, BAI, SATVI) |
| **B05** | **Vegetation Red Edge 1** | **705 nm (15 nm)** | **20 m** | Chlorophyll inflection point, early foliar stress (NDRE) |
| **B06** | Vegetation Red Edge 2 | 740 nm (15 nm) | 20 m | Leaf biomass, chlorophyll content |
| **B07** | Vegetation Red Edge 3 | 783 nm (20 nm) | 20 m | Shoulder of the NIR plateau, LAI |
| **B08** | **NIR (Near-Infrared)** | **842 nm (115 nm)** | **10 m** | Leaf cellular structure, biomass, water/vegetation contrast |
| **B8A** | Narrow NIR | 865 nm (20 nm) | 20 m | Narrow NIR avoiding water-vapor absorption bands |
| **B09** | Water Vapor | 945 nm (20 nm) | 60 m | Atmospheric water vapor estimation |
| **B10** | SWIR – Cirrus | 1375 nm (30 nm) | 60 m | Thin cirrus cloud detection — absent from L2A BOA products |
| **B11** | **SWIR 1** | **1610 nm (90 nm)** | **20 m** | Vegetation/soil moisture, built-up surfaces, dry residues (NDMI, NDBI, SATVI) |
| **B12** | **SWIR 2** | **2190 nm (180 nm)** | **20 m** | Clay minerals, drought, burn scars, senescent vegetation (SATVI) |

*(In bold: the 7 bands used in this lab: `B02`, `B03`, `B04`, `B05`, `B08`, `B11`, `B12`. Wavelengths shown are ESA nominal values; exact center wavelengths vary slightly across S2A/S2B/S2C, e.g., B08 ≈ 833 nm with 106 nm bandwidth.)*

### 4. Spatial Resolutions and Role of Spectral Indices

Sentinel-2 bands are acquired at **10 m**, **20 m**, and **60 m**. Combining a 10 m band (`B04`, `B08`) with a 20 m band (`B05`, `B11`, `B12`) requires **resampling onto a common grid** — here **10 m** using bilinear interpolation, which preserves the spatial sharpness of the visible/NIR bands and limits staircase artifacts. However, the 20 m bands do not gain new optical information: they are oversampled rather than acquired at 10 m.

#### Why compute spectral indices instead of using raw bands?
A **spectral index** mathematically combines two or more bands (often as a normalized ratio $\frac{A - B}{A + B}$) to maximize the contrast between an absorption band and a high-reflectance band:
* **Reduction of multiplicative effects**: variations in solar illumination (slope, aspect, partial shadows) partially cancel out in a ratio;
* **Normalized dynamic range**: normalized difference indices theoretically range from $-1$ to $+1$, facilitating multi-date and multi-sensor comparisons;
* **Targeted biophysical extraction**: each index isolates a specific surface property (chlorophyll activity, water, leaf moisture content, urbanization, dry residues, burned areas).

> **💡 Key Takeaway**  
> A spectral index is **never a direct measurement** of a physical parameter (such as biomass in t/ha), but a **radiometric proxy** sensitive to a combination of biophysical properties, viewing geometry, and background effects (soil, atmosphere).

> **⚠️ Common Pitfalls**  
> 1. **L1C vs L2A**: computing indices on L1C (TOA) imagery instead of L2A (BOA) strongly biases NDVI, EVI, and NDWI due to atmospheric scattering.  
> 2. **Sentinel-2 Offset (`Processing Baseline ≥ 04.00`)**: since January 25, 2022, L2A products have included a radiometric offset `BOA_ADD_OFFSET = -1000` ($\rho = (\text{DN} - 1000) / 10000$). Omitting it adds `+0.10` to all reflectances and severely distorts NDVI, SAVI, EVI, MSAVI, SATVI, and BAI.  
> 3. **Native 20 m resolution**: even when resampled to 10 m, `B05`, `B11`, and `B12` retain an intrinsic 20 m optical resolution (spectral mixing along building edges or narrow streams).  
> 4. **DN values instead of reflectance**: all thresholds in this document assume surface reflectances in $[0, 1]$.

---

## Jupyter Notebook Outline

The notebook [`Tp_IndiceTeledetectionS2.ipynb`](./Tp_IndiceTeledetectionS2.ipynb) is structured into **8 progressive sections**:

| Section | Main Content |
| :--- | :--- |
| **1. Environment Setup** | Automatic conditional installation of the 11 required libraries; **1.1** Library imports + `%autoreload 2` + version check; **1.2** File organization and directory creation |
| **2. Data Acquisition** | **2.1** Study area definition and loading (municipality/city, custom vector file, or BBOX; automatic metric projection `AUTO`); **2.2** Planetary Computer STAC query (automatic climate-based season selection) and windowed COG download of the 7 Sentinel-2 L2A bands |
| **3. Data Preprocessing** | **3.1** Loading and inspection of raw bands; **3.2** BOA calibration (`-1000` offset), reprojection to the target CRS, bilinear resampling to 10 m, and clipping; **3.3** Visual quality control with True-Color RGB (`B04-B03-B02`) and Color-Infrared CIR (`B08-B04-B03`) composites |
| **4. Computation & Mapping of the 12 Spectral Indices** | **4.1** `NDVI` → **4.12** `SATVI`: formula, bands used, literature-sourced indicative ranges (with methodological caveat), key statistics, and thematic map + histogram figure |
| **5. Comparative Analysis of the 12 Indices** | **5.1** Methodological summary table; **5.2** Comparative `3 columns × 4 rows` grid of all 12 indices |
| **6. Territorial Analysis** | Extraction and comparison of median profiles across 4 automatically detected representative land-cover types (*Urban core*, *Agricultural areas*, *Forests*, *Water bodies*) + RGB site map and comparative bar chart |
| **7. GIS & CSV Exports** | Export of the 12 GeoTIFF rasters (`Float32`, metric target CRS, `DEFLATE` compression), 2 UTF-8 CSV tables, and inventory of generated PNG figures |
| **8. Questions & Conclusion** | **5 analytical questions** (preprocessing, spatial interpretation, index comparison, spectral confusions/limitations, threshold classification) + executable **exploratory multi-index threshold classification** with exported thematic map |

---

## Installation and Execution

### Option 1 — Via Conda / Mamba (recommended for GDAL / PROJ / Rasterio)

```bash
conda env create -f environment.yml
conda activate tp2-sentinel2-indices
jupyter lab Tp_IndiceTeledetectionS2.ipynb
```

### Option 2 — Via `pip` in a Virtual Environment

```bash
python -m venv .venv
# Windows (PowerShell): .venv\Scripts\Activate.ps1
# Linux / macOS       : source .venv/bin/activate
pip install -r requirements.txt
jupyter lab Tp_IndiceTeledetectionS2.ipynb
```

### Option 3 — Direct Execution Inside the Notebook

The first code cell of the notebook (**Section 1**) automatically checks for the 11 required libraries (`numpy`, `pandas`, `matplotlib`, `scipy`, `rasterio`, `geopandas`, `shapely`, `pyproj`, `pystac-client`, `planetary-computer`, `requests`) and installs only those that are missing.

### Full Command-Line Execution (Without Opening Jupyter)

```bash
# Default area (Rennes) configured in config.yaml
python -m scripts.run_all

# Another French municipality (by name or INSEE code)
python -m scripts.run_all --commune Nantes
python -m scripts.run_all --insee 29019

# International examples (e.g., Benin, Senegal — local UTM CRS and dry season auto-detected)
python -m scripts.run_all --commune Parakou --country Bénin
python -m scripts.run_all --commune Cotonou --country Bénin
python -m scripts.run_all --commune Dakar --country Sénégal

# Enable parallel block-wise Dask/xarray computation (recommended for large extents)
python -m scripts.run_all --commune Parakou --country Bénin --chunked

# Use a custom vector file (.gpkg, .geojson, .shp, .kml) or a WGS 84 BBOX
python -m scripts.run_all --aoi data/vector/my_area.geojson --label MyArea
python -m scripts.run_all --bbox 2.35 6.34 2.48 6.41 --label Cotonou_Coast
```

### Centralized Configuration (`config.yaml`)

Default project parameters (default municipality/country, input/output paths, STAC search criteria, Sentinel-2 bands, index parameters, Dask chunk size, logging level, and reference territorial sites) are centralized in [`config.yaml`](./config.yaml) and loaded by [`scripts/config.py`](./scripts/config.py).

---

## Changing the Study Area

In **Section 2.1** of the notebook, modify the parameters at the top of the cell and re-run:

```python
# Option A (default): any municipality or city worldwide
COMMUNE_NAME = "Rennes"   # e.g., "Nantes", "Parakou", "Cotonou", "Bohicon", "Dakar"
COUNTRY = "France"        # e.g., "France", "Bénin", "Sénégal", "Maroc", "Canada"
CODE_INSEE = None         # France only (optional: e.g., "44109", "29019")

# Option B: local vector file (.gpkg, .geojson, .shp, .kml, .zip)
CUSTOM_AOI_PATH = None    # e.g., "data/vector/my_boundary.geojson"
CUSTOM_AOI_LAYER = None   # Optional (for multi-layer GeoPackages)

# Option C: WGS 84 bounding box [lon_min, lat_min, lon_max, lat_max]
CUSTOM_BBOX_WGS84 = None  # e.g., Cotonou: [2.35, 6.34, 2.48, 6.41]

# Custom label (Options B/C) and metric projection ("AUTO" recommended)
ZONE_LABEL = None
TARGET_CRS_MODE = "AUTO"  # "AUTO" -> EPSG:2154 (France) or local UTM (e.g., EPSG:32631 in Benin)
```

In **Section 2.2**, the seasonal window (`SEASON_START`, `SEASON_END`) and maximum cloud cover (`MAX_CLOUD_COVER`) can also be customized.

Everything adapts automatically worldwide:
* **Administrative boundaries**: **IGN Admin Express** in France, **OpenStreetMap Nominatim** elsewhere;
* **Automatic metric projection (`AUTO`)**: `EPSG:2154` (Lambert-93) in metropolitan France, **local WGS 84 UTM zone** anywhere else (e.g., `EPSG:32631` for Benin, `EPSG:32628` for Senegal, `EPSG:32738` for Madagascar);
* **Seasonal STAC window**: summer (`06-01` → `08-31`) in the northern temperate zone, **dry season (`11-01` → `03-31`)** in the northern tropics (Benin / West Africa), southern dry season (`05-01` → `10-31`) in the Southern Hemisphere, with automatic full-year fallback;
* **Zone-isolated caches and exports**, **automatic detection of the 4 land-cover types**, and **map coordinate axes** adjusted automatically to the study area.

---

## The 12 Spectral Indices Computed (Theoretical Foundations and Limitations)

All indices exclusively use the 7 Sentinel-2 bands in BOA surface reflectance $[0, 1]$:  
`B02` (Blue, 490 nm, 10 m), `B03` (Green, 560 nm, 10 m), `B04` (Red, 665 nm, 10 m), `B05` (Red Edge 1, 705 nm, 20 m), `B08` (NIR, 842 nm, 10 m), `B11` (SWIR1, 1610 nm, 20 m), `B12` (SWIR2, 2190 nm, 20 m).

### Summary Table of Formulas and References

| # | Index | Theme | Formula | Bands | Theoretical Bounds ($\rho \in [0,1]$) | Reference |
| :-: | :--- | :--- | :--- | :--- | :---: | :--- |
| 1 | **NDVI** | Vegetation | `(B08 - B04) / (B08 + B04)` | `B08`, `B04` | `[-1, +1]` | Rouse et al. (1974); NASA / USGS |
| 2 | **SAVI** | Vegetation / Soil | `((B08 - B04) / (B08 + B04 + 0.5)) * 1.5` | `B08`, `B04` | `[-1, +1]` | Huete (1988); USGS |
| 3 | **EVI** | Dense vegetation | `2.5 * ((B08 - B04) / (B08 + 6*B04 - 7.5*B02 + 1))` | `B08`, `B04`, `B02` | Useful range `[-1, +1]` *(unbounded)* | Huete et al. (2002); NASA MODIS / USGS |
| 4 | **GNDVI** | Chlorophyll | `(B08 - B03) / (B08 + B03)` | `B08`, `B03` | `[-1, +1]` | Gitelson et al. (1996); ESA Sentinel Hub |
| 5 | **ARVI** | Vegetation / Atmosphere | `(B08 - (2*B04 - B02)) / (B08 + (2*B04 - B02))` | `B08`, `B04`, `B02` | Useful range `[-1, +1]` *(unbounded)* | Kaufman & Tanré (1992); NASA EOSDIS |
| 6 | **NDWI** | Water (McFeeters) | `(B03 - B08) / (B03 + B08)` | `B03`, `B08` | `[-1, +1]` | McFeeters (1996); ESA Sentinel Hub |
| 7 | **NDMI** | Canopy moisture | `(B08 - B11) / (B08 + B11)` | `B08`, `B11` | `[-1, +1]` | Gao (1996); USGS / ESA Sentinel Hub |
| 8 | **MSAVI** | Self-adjusting vegetation / soil | `(2*B08 + 1 - sqrt((2*B08 + 1)^2 - 8*(B08 - B04))) / 2` | `B08`, `B04` | `[-1, +1]` | Qi et al. (1994); USGS |
| 9 | **NDBI** | Built-up / urbanization | `(B11 - B08) / (B11 + B08)` | `B11`, `B08` | `[-1, +1]` | Zha et al. (2003); ESA Sentinel Hub |
| 10 | **NDRE** | Red-edge chlorophyll | `(B08 - B05) / (B08 + B05)` | `B08`, `B05` | `[-1, +1]` | Barnes et al. (2000); ESA Sentinel-2 |
| 11 | **BAI** | Burned areas | `1 / ((0.1 - B04)^2 + (0.06 - B08)^2)` | `B04`, `B08` | `(0, +∞)` *(capped at 1000)* | Chuvieco et al. (2002); ESA / IDB |
| 12 | **SATVI** | Total vegetation (green + dry) | `((B11 - B04) / (B11 + B04 + 0.5)) * 1.5 - (B12 / 2)` | `B11`, `B04`, `B12` | `[-1.5, +1.0]` | Marsett et al. (2006); USDA-ARS / IDB |

### Physical Principles and Methodological Limitations

> **⚠️ Indicative Nature of Thresholds**  
> The value ranges presented in [`Tp_IndiceTeledetectionS2.ipynb`](./Tp_IndiceTeledetectionS2.ipynb) are based on classic orders of magnitude from the literature (NASA, USGS, ESA / Sentinel Hub, USDA-ARS) for **Bottom-of-Atmosphere (BOA) surface reflectance** data. **These thresholds are indicative**: actual values depend on the season, soil brightness and moisture, atmospheric conditions, land-cover type, biome (temperate, tropical, arid), and sensor. Some indices (`BAI`, `SATVI`) do not have universal fixed thresholds.

* **NDVI (Rouse et al., 1974)**: contrasts chlorophyll absorption in the Red (`B04`) against leaf mesophyll scattering in the NIR (`B08`). Indicative single-date ranges: $< 0$ (water), $0\text{–}0.2$ (sand, bare soils, bare agricultural fields, built-up areas), $0.2\text{–}0.5$ (sparse to moderate vegetation: shrubs, grasslands, young or senescent crops), $> 0.5$ (peak-growth crops, forests; $0.6\text{–}0.9$ for very dense canopies) *(NASA; USGS; [Mohammedshum et al., Remote Sens. 2023, 15(24), 5647](https://doi.org/10.3390/rs15245647))*. In multi-temporal monitoring, seasonal profiles help distinguish evergreen forests, rainfed crops, and dry-season irrigated fields. *Limitations*: saturates at high biomass ($\text{LAI} > 3$); sensitive to bare soil brightness and aerosols.
* **SAVI (Huete, 1988)**: introduces a soil-adjustment factor $L = 0.5$ to minimize bare soil influence over sparse canopies, with the $(1 + L) = 1.5$ factor keeping the theoretical range within $[-1, +1]$. *Limitations*: fixed $L$ is not optimal across all vegetation cover fractions.
* **EVI (Huete et al., 2002)**: corrects for aerosol scattering using the Blue band (`B02`) and reduces saturation over dense forests via the $+1$ term. *Limitations*: strictly requires reflectances in $[0, 1]$; not strictly bounded (potential denominator instability over very bright/blue surfaces, clipped to `[-1.5, +1.5]` in code); sensitive to topography.
* **GNDVI (Gitelson et al., 1996)**: replaces Red with Green (`B03`), which penetrates deeper into the canopy and is more sensitive to chlorophyll variations in closed canopies. *Limitations*: less discriminating over very sparse cover; algebraic identity $\text{GNDVI} = -\text{NDWI}_{\text{McFeeters}}$.
* **ARVI (Kaufman & Tanré, 1992)**: mitigates atmospheric scattering (urban aerosols, dry haze, dust) via the combination $2\cdot\text{Red} - \text{Blue}$. *Limitations*: not strictly bounded when $2\cdot\text{Red} - \text{Blue} < 0$ (clipped to `[-1.5, +1.5]` in code); sensitive to `B02` atmospheric correction quality and very bright soils.
* **NDWI — McFeeters (1996)**: exploits water's relative reflectance in the Green (`B03`) versus near-total absorption in the NIR (`B08`). *Limitations*: possible confusion with dark rooftops and urban shadows; not to be confused with Gao's (1996) NDWI, referred to here as `NDMI`.
* **NDMI (Gao, 1996; Wilson & Sader, 2002)**: measures canopy water content by contrasting `B08` (leaf structure) against `B11` (liquid water absorption in SWIR1); it detects water stress earlier than NDVI. *Limitations*: native 20 m resolution of `B11`; positive values also occur over water (cross-check with `NDWI`/`NDVI`); algebraic identity $\text{NDMI} = -\text{NDBI}$.
* **MSAVI / MSAVI2 (Qi et al., 1994)**: implicitly computes an adaptive soil factor $L$ per pixel (from $1$ over bare soil to $0$ over closed canopy). *Limitations*: non-linear formula requiring reflectances in $[0, 1]$; residual saturation at high biomass.
* **NDBI (Zha et al., 2003)**: exploits the high reflectance of mineral materials in SWIR1 (`B11`) compared to NIR (`B08`). *Major limitation*: strong spectral confusion between built-up surfaces and **dry bare soils** (plowed fields, laterite, dry savanna in the dry season). Always combine with `NDVI` or multi-date imagery.
* **NDRE (Barnes et al., 2000)**: uses the Sentinel-2 *Red Edge* (`B05`, 705 nm), which saturates less than Red, to monitor chlorophyll and nitrogen stress in closed canopies (computed here with `B08`/`B05`; some protocols use `B8A` or `B07`). *Limitations*: native 20 m resolution of `B05`; less suited to very sparse cover.
* **BAI (Chuvieco et al., 2002)**: computes the inverse squared spectral distance to the charcoal convergence point $(0.10, 0.06)$ in the `(Red, NIR)` plane. *Major limitation*: strictly positive, unbounded, with no universal fixed thresholds, and highly prone to **non-fire false positives** (water, shadows, slate roofs, dark asphalt), whereas bright bare soils remain low (`< 40`). For fire mapping, mask water/built-up areas or use multi-temporal `dNBR`.
* **SATVI (Marsett et al., 2006)**: estimates **total** vegetation cover (green + dry: stubble, crop residues, senescent grass) via the `SWIR1`/`Red` contrast adjusted by `SWIR2/2` (theoretical bounds `[-1.5, +1.0]`, no universal fixed thresholds). *Limitations*: two native 20 m SWIR bands; sensitive to surface moisture and clay minerals/rooftops.

---

## Generated Outputs

Outputs are automatically exported to `outputs/` (isolated by subfolder according to the study area):

* **12 GeoTIFF rasters** (`outputs/indices_geotiff/`): `Float32`, metric CRS of the study area, `DEFLATE` compression, with embedded metadata (ready to open directly in QGIS);
* **16 high-resolution PNG figures** (`outputs/figures/`, 15 via CLI + threshold map generated in Section 8 of the notebook):
  * RGB / CIR visualization figure (`controle_qualite_rgb_irc.png`);
  * 12 individual thematic map + annotated histogram figures (`indice_<NAME>.png`);
  * `3 × 4` comparison grid of the 12 indices (`comparaison_grille_3x4.png`);
  * territorial analysis synthesis across 4 representative land-cover types (`analyse_territoriale_<zone>.png`);
  * exploratory multi-index threshold classification map (`classification_seuillage.png`);
* **2 UTF-8 CSV tables** (`outputs/stats/`):
  * complete descriptive statistics for all 12 indices (`statistiques_indices_<zone>.csv`);
  * median spectral profiles across the 4 representative land-cover types (`profils_territoriaux_<zone>.csv`).

---

## Open Data Sources and Teaching Notes

### Open Data Sources
* **Sentinel-2 L2A imagery**: ESA Copernicus via [Microsoft Planetary Computer STAC](https://planetarycomputer.microsoft.com/dataset/sentinel-2-l2a) (open Cloud-Optimized GeoTIFF access without authentication).
* **Administrative boundaries**: **IGN Admin Express** via the [API Géo (`geo.api.gouv.fr`)](https://geo.api.gouv.fr/decoupage-administratif/communes) with a fallback to IGN Géoplateforme WFS and **OpenStreetMap Nominatim**.

### Teaching Notes and Troubleshooting
* Files already downloaded in `data/vector/`, `data/raw/`, and `data/processed/` are automatically cached per study area (pass `force=True` or `--force` to trigger a fresh download).
* **PROJ/GDAL conflicts on Windows (PostGIS / QGIS / Conda)**: [`scripts/__init__.py`](./scripts/__init__.py) automatically configures `PROJ_DATA`, `GDAL_DATA`, and `Library/bin` before importing `geopandas` and `rasterio`.
* **Editing scripts during a Jupyter session**: `%autoreload 2` is enabled in Section `1.1`; after major environment changes, simply restart the kernel (*Restart Kernel*).
* The **5 questions in Section 8** (including the exploratory multi-index threshold classification exercise) provide a ready-to-use analysis report framework.

## Authors

- **Murielle HOUNGAN**

## Contributing

Contributions are welcome! Feel free to open an issue or submit a pull request.

## License
