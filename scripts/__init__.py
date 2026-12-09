# -*- coding: utf-8 -*-
"""Package `scripts` pour le TP2 : Les indices de télédétection avec Sentinel-2.

Configure automatiquement `PROJ_DATA`, `GDAL_DATA` et les chemins DLL Conda dès l'import,
et expose une API publique claire (`download_data`, `preprocess_images`, `compute_all_indices`,
`compute_all_indices_chunked`, `export_all`, `load_config`, `get_zone_paths`, `run_pipeline`).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _bootstrap_geospatial_env() -> None:
    """Configure PROJ_DATA, GDAL_DATA et DLLs Windows avant l'import de pyproj/geopandas/rasterio."""
    prefix = Path(sys.prefix)

    win_bin = prefix / "Library" / "bin"
    if win_bin.exists():
        win_bin_str = str(win_bin)
        if win_bin_str not in os.environ.get("PATH", ""):
            os.environ["PATH"] = win_bin_str + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(win_bin_str)
            except OSError:
                pass

    for candidate in (
        prefix / "Library" / "share" / "proj",
        prefix / "share" / "proj",
    ):
        if (candidate / "proj.db").exists():
            os.environ["PROJ_DATA"] = str(candidate)
            os.environ["PROJ_LIB"] = str(candidate)
            break

    for candidate in (
        prefix / "Library" / "share" / "gdal",
        prefix / "share" / "gdal",
    ):
        if candidate.exists():
            os.environ["GDAL_DATA"] = str(candidate)
            break


_bootstrap_geospatial_env()


def __getattr__(name: str):
    """Import paresseux de l'API publique afin d'éviter les chargements lourds inutiles à l'import."""
    _exports = {
        "load_config": ("scripts.config", "load_config"),
        "get_zone_paths": ("scripts.config", "get_zone_paths"),
        "create_project_structure": ("scripts.config", "create_project_structure"),
        "download_data": ("scripts.download_data", "download_data"),
        "download_study_area_boundary": ("scripts.download_data", "download_study_area_boundary"),
        "download_sentinel2_bands": ("scripts.download_data", "download_sentinel2_bands"),
        "preprocess_images": ("scripts.preprocessing", "preprocess_images"),
        "compute_all_indices": ("scripts.indices", "compute_all_indices"),
        "compute_all_indices_chunked": ("scripts.indices", "compute_all_indices_chunked"),
        "export_all": ("scripts.export_outputs", "export_all"),
        "run_pipeline": ("scripts.run_all", "run_pipeline"),
    }
    if name in _exports:
        mod_name, attr_name = _exports[name]
        module = __import__(mod_name, fromlist=[attr_name])
        return getattr(module, attr_name)
    raise AttributeError(f"module 'scripts' has no attribute {name!r}")


__all__ = [
    "load_config",
    "get_zone_paths",
    "create_project_structure",
    "download_data",
    "download_study_area_boundary",
    "download_sentinel2_bands",
    "preprocess_images",
    "compute_all_indices",
    "compute_all_indices_chunked",
    "export_all",
    "run_pipeline",
]
