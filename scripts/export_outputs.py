# -*- coding: utf-8 -*-
"""Export automatique des livrables finaux (GeoTIFF Float32 et tableaux CSV UTF-8)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import rasterio

from scripts.config import (
    COMMUNE_NAME,
    LOG_FILE,
    LOG_LEVEL,
    STATS_DIR,
    get_zone_paths,
    slugify_zone,
)
from scripts.indices import INDICES_METADATA, INDICES_ORDER
from scripts.logging_utils import get_logger

logger = get_logger(__name__, level=LOG_LEVEL, log_file=LOG_FILE)


def export_indices_geotiff(
    indices: Dict[str, np.ndarray],
    profile: Dict[str, Any],
    metadata: Dict[str, Any],
    output_dir: Optional[Path] = None,
    zone_name: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, Path]:
    """Exporte chacun des 12 indices spectraux en GeoTIFF Float32 géoréférencé (compression DEFLATE)."""
    label = zone_name or metadata.get("zone_name", COMMUNE_NAME)
    slug = slugify_zone(label)
    crs_str = str(profile.get("crs", "EPSG:2154"))
    epsg_tag = crs_str.split(":")[-1] if ":" in crs_str else "proj"
    out_dir = Path(output_dir) if output_dir is not None else get_zone_paths(label, target_crs=crs_str)["geotiff_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    exported: Dict[str, Path] = {}

    base_profile = {
        "driver": "GTiff",
        "height": profile["height"],
        "width": profile["width"],
        "count": 1,
        "dtype": "float32",
        "crs": profile["crs"],
        "transform": profile["transform"],
        "nodata": float("nan"),
        "compress": "deflate",
        "tiled": True,
    }

    for name in INDICES_ORDER:
        arr = indices[name].astype(np.float32)
        out_path = out_dir / f"{slug}_{name.lower()}_{epsg_tag}.tif"
        meta = INDICES_METADATA[name]
        try:
            with rasterio.open(out_path, "w", **base_profile) as dst:
                dst.write(arr, 1)
                dst.set_band_description(1, name)
                dst.update_tags(
                    zone_name=label,
                    index_name=name,
                    full_name=meta["full_name"],
                    formula=meta["formula_text"],
                    bands=meta["bands"],
                    sentinel2_product=str(metadata.get("product_id", "")),
                    acquisition_date=str(metadata.get("date", "")),
                )
        except Exception as exc:
            logger.error("Erreur lors de l'export GeoTIFF de %s vers %s : %s", name, out_path, exc)
            raise RuntimeError(f"Échec de l'export GeoTIFF pour {name} : {exc}") from exc

        exported[name] = out_path
        if verbose:
            size_kb = out_path.stat().st_size / 1024.0
            print(f"  - GeoTIFF exporté : {out_path.name} ({size_kb:.0f} Ko)")

    return exported


def export_statistics_csv(
    stats_df: pd.DataFrame,
    profiles_df: Optional[pd.DataFrame] = None,
    zone_name: str = COMMUNE_NAME,
    verbose: bool = True,
) -> Dict[str, Path]:
    """Exporte les tableaux statistiques et territoriaux au format CSV UTF-8."""
    STATS_DIR.mkdir(parents=True, exist_ok=True)
    paths = get_zone_paths(zone_name)
    exported: Dict[str, Path] = {}

    stats_df.to_csv(paths["stats_csv"], index=False, encoding="utf-8-sig")
    exported["stats"] = paths["stats_csv"]
    if verbose:
        print(f"  - Statistiques indices     : {paths['stats_csv'].name}")

    if profiles_df is not None:
        profiles_df.to_csv(paths["territorial_csv"], index=False, encoding="utf-8-sig")
        exported["territorial"] = paths["territorial_csv"]
        if verbose:
            print(f"  - Profils territoriaux     : {paths['territorial_csv'].name}")

    return exported


def export_all(
    indices: Dict[str, np.ndarray],
    profile: Dict[str, Any],
    stats_df: pd.DataFrame,
    profiles_df: Optional[pd.DataFrame],
    metadata: Dict[str, Any],
    zone_name: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Point d'entrée public unifié : exporte les 12 GeoTIFF et les tableaux CSV."""
    label = zone_name or metadata.get("zone_name", COMMUNE_NAME)
    geotiff_paths = export_indices_geotiff(indices, profile, metadata, zone_name=label, verbose=verbose)
    csv_paths = export_statistics_csv(stats_df, profiles_df=profiles_df, zone_name=label, verbose=verbose)
    return {
        "geotiff": geotiff_paths,
        "csv": csv_paths,
    }
