# -*- coding: utf-8 -*-
"""Prétraitements radiométriques et géométriques des bandes Sentinel-2 L2A sur toute zone d'étude.

Étapes méthodologiques :
1. Vérification des systèmes de coordonnées (CRS natif UTM vs cible EPSG:2154 Lambert-93).
2. Construction d'une grille de référence commune à 10 m alignée sur l'emprise de la zone d'étude.
3. Reprojection et rééchantillonnage bilinéaire (bandes 20 m -> 10 m : B05, B11, B12).
4. Conversion des comptes numériques (DN) en réflectance de surface BOA [0, 1] avec prise en compte
   de l'offset radiométrique Sentinel-2 Processing Baseline >= 04.00 (BOA_ADD_OFFSET = -1000).
5. Découpage (clip) exact sur le polygone de la zone d'étude et sauvegarde d'un stack GeoTIFF Float32.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject

from scripts.config import (
    BAND_INFO,
    COMMUNE_NAME,
    LOG_FILE,
    LOG_LEVEL,
    REQUIRED_BANDS,
    S2_STACK_TIF,
    TARGET_CRS,
    TARGET_RESOLUTION,
    create_project_structure,
    get_zone_paths,
)
from scripts.logging_utils import get_logger

logger = get_logger(__name__, level=LOG_LEVEL, log_file=LOG_FILE)


def parse_baseline_version(baseline_str: str) -> float:
    """Convertit une chaîne de Processing Baseline Sentinel-2 (ex. '05.11') en flottant."""
    try:
        return float(str(baseline_str).strip())
    except (TypeError, ValueError):
        return 4.0


def dn_to_surface_reflectance(
    dn_array: np.ndarray,
    processing_baseline: str = "05.00",
    nodata_value: float = 0.0,
) -> np.ndarray:
    """Convertit les comptes numériques (DN) Sentinel-2 L2A en réflectance de surface (BOA)."""
    baseline_val = parse_baseline_version(processing_baseline)
    arr = dn_array.astype(np.float32)
    invalid = (dn_array == nodata_value) | ~np.isfinite(arr)

    if baseline_val >= 4.0:
        refl = (arr - 1000.0) / 10000.0
    else:
        refl = arr / 10000.0

    refl = np.clip(refl, 0.0001, 1.0)
    refl[invalid] = np.nan
    return refl


def preprocess_sentinel2_stack(
    band_paths: Dict[str, Path],
    aoi_gdf: gpd.GeoDataFrame,
    metadata: Optional[Dict[str, Any]] = None,
    zone_name: Optional[str] = None,
    target_crs: Optional[str] = None,
    resolution: float = TARGET_RESOLUTION,
    force: bool = False,
    verbose: bool = True,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any], pd.DataFrame]:
    """Reprojette, rééchantillonne à 10 m, calibre en réflectance et découpe les 7 bandes sur la zone d'étude.

    Si `target_crs` vaut `None` ou `"AUTO"`, utilise automatiquement le CRS métrique de `aoi_gdf`
    (ex. `EPSG:2154` en France, `EPSG:32631` au Bénin).
    """
    create_project_structure(verbose=False)
    gdf = aoi_gdf
    metadata = metadata or {}

    resolved_crs = (
        str(gdf.crs or TARGET_CRS)
        if (target_crs is None or str(target_crs).upper() == "AUTO")
        else str(target_crs)
    )
    if str(gdf.crs) != resolved_crs:
        gdf = gdf.to_crs(resolved_crs)
    target_crs = resolved_crs

    label = zone_name or metadata.get("zone_name") or (
        str(gdf["nom_commune"].iloc[0]) if "nom_commune" in gdf.columns else COMMUNE_NAME
    )
    stack_path = get_zone_paths(label, target_crs=target_crs)["stack_tif"]

    if stack_path.exists() and not force:
        expected_pid = str(metadata.get("product_id", ""))
        cached_pid = ""
        try:
            with rasterio.open(stack_path) as src:
                cached_pid = str(src.tags().get("product_id", ""))
        except Exception:
            cached_pid = ""
        if not expected_pid or cached_pid == expected_pid:
            bands_dict, profile = load_preprocessed_stack(stack_path)
            qc_df = compute_bands_qc_table(bands_dict)
            return bands_dict, profile, qc_df

    # 1. Construction de la grille de référence commune dans target_crs à la résolution cible (10 m)
    minx, miny, maxx, maxy = gdf.total_bounds
    grid_minx = math.floor(minx / resolution) * resolution
    grid_miny = math.floor(miny / resolution) * resolution
    grid_maxx = math.ceil(maxx / resolution) * resolution
    grid_maxy = math.ceil(maxy / resolution) * resolution

    width = int(round((grid_maxx - grid_minx) / resolution))
    height = int(round((grid_maxy - grid_miny) / resolution))
    dst_transform = from_origin(grid_minx, grid_maxy, resolution, resolution)

    # Masque booléen de la zone d'étude (True = hors zone -> NaN)
    outside_mask = geometry_mask(
        geometries=gdf.geometry,
        out_shape=(height, width),
        transform=dst_transform,
        invert=False,
    )

    baseline_str = str(metadata.get("processing_baseline", "05.00"))
    if verbose:
        print("=" * 72)
        print(f"PRÉTRAITEMENT SENTINEL-2 L2A — {label.upper()} ({target_crs}, {resolution:.0f} m)")
        print("=" * 72)
        print(f"  Grille de sortie    : {width} colonnes x {height} lignes (résolution {resolution:.0f} m)")
        print(f"  Processing Baseline : {baseline_str} (offset BOA -1000 appliqué : {parse_baseline_version(baseline_str) >= 4.0})")
        print(f"  Pixels dans la zone : {(~outside_mask).sum():,} / {width * height:,} ({(~outside_mask).mean() * 100:.1f} %)")

    bands_dict: Dict[str, np.ndarray] = {}

    for band in REQUIRED_BANDS:
        src_path = band_paths[band]
        try:
            with rasterio.open(src_path) as src:
                src_crs = src.crs
                src_res = src.res[0]
                raw_dn = src.read(1)

                src_refl = dn_to_surface_reflectance(
                    raw_dn,
                    processing_baseline=baseline_str,
                    nodata_value=src.nodata if src.nodata is not None else 0.0,
                )

                dst_arr = np.full((height, width), np.nan, dtype=np.float32)
                reproject(
                    source=src_refl,
                    destination=dst_arr,
                    src_transform=src.transform,
                    src_crs=src_crs,
                    src_nodata=np.nan,
                    dst_transform=dst_transform,
                    dst_crs=target_crs,
                    dst_nodata=np.nan,
                    resampling=Resampling.bilinear,
                )

                dst_arr[outside_mask] = np.nan
                dst_arr = np.where(np.isfinite(dst_arr), np.clip(dst_arr, 0.0001, 1.0), np.nan).astype(np.float32)
                bands_dict[band] = dst_arr

                if verbose:
                    valid = dst_arr[np.isfinite(dst_arr)]
                    print(
                        f"  - {band} ({src_res:.0f} m {src_crs} -> {resolution:.0f} m {target_crs}) | "
                        f"médiane={np.median(valid):.4f}, P02={np.percentile(valid, 2):.4f}, P98={np.percentile(valid, 98):.4f}"
                    )
        except Exception as exc:
            logger.error("Erreur de prétraitement sur la bande %s (%s) : %s", band, src_path, exc)
            raise RuntimeError(f"Échec du prétraitement pour la bande {band} : {exc}") from exc

    profile: Dict[str, Any] = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": len(REQUIRED_BANDS),
        "dtype": "float32",
        "crs": target_crs,
        "transform": dst_transform,
        "nodata": float("nan"),
        "compress": "deflate",
        "tiled": True,
    }

    with rasterio.open(stack_path, "w", **profile) as dst:
        for idx, band in enumerate(REQUIRED_BANDS, start=1):
            dst.write(bands_dict[band], idx)
            dst.set_band_description(idx, band)
        dst.update_tags(
            zone_name=label,
            product_id=str(metadata.get("product_id", "")),
            acquisition_date=str(metadata.get("date", "")),
            processing_baseline=baseline_str,
            units="surface_reflectance_BOA_0_1",
        )

    if verbose:
        print(f"Stack multi-bandes sauvegardé : {stack_path.name}")

    qc_df = compute_bands_qc_table(bands_dict)
    return bands_dict, profile, qc_df


def load_preprocessed_stack(stack_path: Path = S2_STACK_TIF) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Charge le stack multi-bandes Sentinel-2 prétraité depuis un fichier GeoTIFF."""
    bands_dict: Dict[str, np.ndarray] = {}
    try:
        with rasterio.open(stack_path) as src:
            profile = src.profile.copy()
            descriptions = src.descriptions
            for idx in range(1, src.count + 1):
                bname = descriptions[idx - 1] if descriptions and descriptions[idx - 1] else REQUIRED_BANDS[idx - 1]
                bands_dict[bname] = src.read(idx).astype(np.float32)
    except Exception as exc:
        logger.error("Impossible de lire le stack prétraité %s : %s", stack_path, exc)
        raise RuntimeError(f"Erreur de lecture du raster {stack_path} : {exc}") from exc
    return bands_dict, profile


# Alias public explicite pour appels externes et tests
preprocess_images = preprocess_sentinel2_stack


def compute_bands_qc_table(bands_dict: Dict[str, np.ndarray]) -> pd.DataFrame:
    """Calcule un tableau synthétique de contrôle qualité radiométrique pour les 7 bandes."""
    rows = []
    for band in REQUIRED_BANDS:
        arr = bands_dict[band]
        valid = arr[np.isfinite(arr)]
        info = BAND_INFO[band]
        rows.append(
            {
                "Bande": band,
                "Nom": info["name"],
                "Longueur_onde_nm": info["wavelength_nm"],
                "Resolution_native_m": info["resolution_m"],
                "Min": round(float(np.min(valid)), 4),
                "P02": round(float(np.percentile(valid, 2)), 4),
                "Mediane": round(float(np.median(valid)), 4),
                "Moyenne": round(float(np.mean(valid)), 4),
                "Ecart_type": round(float(np.std(valid)), 4),
                "P98": round(float(np.percentile(valid, 98)), 4),
                "Max": round(float(np.max(valid)), 4),
                "Pixels_valides": int(valid.size),
            }
        )
    return pd.DataFrame(rows)
