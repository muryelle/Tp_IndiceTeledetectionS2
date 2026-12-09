# -*- coding: utf-8 -*-
"""Orchestrateur modulaire du pipeline TP2 avec séparation stricte des responsabilités.

Chaque étape est exposée sous forme de fonction indépendante et testable :
- `download(...)`        : acquisition des limites (IGN/OSM/vecteur/BBOX) et des bandes Sentinel-2 L2A
- `preprocess(...)`      : calibration BOA, reprojection EPSG:2154, rééchantillonnage 10 m, clip
- `compute_indices(...)` : calcul des 12 indices (NumPy vectorisé ou Dask/xarray par blocs)
- `visualize(...)`       : génération des figures PNG (RGB/IRC, 12 indices, grille 3x4, territoriale)
- `export(...)`          : export des 12 GeoTIFF et des tableaux CSV

Exemples d'utilisation :
    python -m scripts.run_all
    python -m scripts.run_all --commune Nantes
    python -m scripts.run_all --insee 29019 --chunked
    python -m scripts.run_all --aoi data/vector/ma_zone.geojson --label MaZone
    python -m scripts.run_all --bbox -1.75 48.07 -1.60 48.16 --label Secteur_Rennes
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.config import (
    COMMUNE_NAME,
    COUNTRY_NAME,
    DASK_CHUNK_SIZE,
    DEFAULT_TARGET_CRS_MODE,
    LOG_FILE,
    LOG_LEVEL,
    MAX_CLOUD_COVER,
    USE_DASK_CHUNKING,
    create_project_structure,
)
from scripts.download_data import download_data
from scripts.export_outputs import export_all
from scripts.indices import (
    INDICES_ORDER,
    compute_all_indices,
    compute_all_indices_chunked,
    compute_indices_statistics,
    extract_territorial_profiles,
)
from scripts.logging_utils import get_logger
from scripts.preprocessing import preprocess_images
from scripts.visualization import (
    plot_index_map_and_histogram,
    plot_indices_grid_3x4,
    plot_rgb_quality_control,
    plot_territorial_analysis,
)

logger = get_logger("tp2.pipeline", level=LOG_LEVEL, log_file=LOG_FILE)


def download(
    commune_name: Optional[str] = COMMUNE_NAME,
    country: Optional[str] = COUNTRY_NAME,
    code_insee: Optional[str] = None,
    custom_aoi_path: Optional[str] = None,
    custom_aoi_layer: Optional[str] = None,
    custom_bbox_wgs84: Optional[Sequence[float]] = None,
    zone_label: Optional[str] = None,
    target_crs: Optional[str] = DEFAULT_TARGET_CRS_MODE,
    max_cloud_cover: float = MAX_CLOUD_COVER,
    season_start: Optional[str] = None,
    season_end: Optional[str] = None,
    force: bool = False,
    verbose: bool = True,
) -> Tuple[Any, Dict[str, Path], Dict[str, Any], str]:
    """Étape 1 : télécharge les limites administratives (ou charge un fichier vecteur) et Sentinel-2 L2A."""
    aoi_gdf, band_paths, metadata = download_data(
        commune_name=commune_name,
        country=country,
        code_insee=code_insee,
        custom_aoi_path=custom_aoi_path,
        custom_aoi_layer=custom_aoi_layer,
        custom_bbox_wgs84=custom_bbox_wgs84,
        zone_label=zone_label,
        target_crs=target_crs,
        max_cloud_cover=max_cloud_cover,
        season_start=season_start,
        season_end=season_end,
        force=force,
        verbose=verbose,
    )
    resolved_zone = str(aoi_gdf["nom_commune"].iloc[0])
    return aoi_gdf, band_paths, metadata, resolved_zone


def preprocess(
    band_paths: Dict[str, Path],
    aoi_gdf: Any,
    metadata: Dict[str, Any],
    zone_name: str,
    force: bool = False,
    verbose: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any], Any]:
    """Étape 2 : calibre en réflectance BOA, reprojette en EPSG:2154, rééchantillonne à 10 m et découpe."""
    return preprocess_images(
        band_paths=band_paths,
        aoi_gdf=aoi_gdf,
        metadata=metadata,
        zone_name=zone_name,
        force=force,
        verbose=verbose,
    )


def compute_indices(
    bands_dict: Dict[str, Any],
    use_dask: bool = USE_DASK_CHUNKING,
    chunk_size: int = DASK_CHUNK_SIZE,
    verbose: bool = True,
) -> Tuple[Dict[str, Any], Any]:
    """Étape 3 : calcule les 12 indices spectraux (NumPy ou Dask/xarray) et leurs statistiques."""
    if use_dask:
        indices = compute_all_indices_chunked(bands_dict, chunk_size=chunk_size, verbose=verbose)
    else:
        indices = compute_all_indices(bands_dict, verbose=verbose)
    stats_df = compute_indices_statistics(indices)
    return indices, stats_df


def visualize(
    bands_dict: Dict[str, Any],
    indices: Dict[str, Any],
    profile: Dict[str, Any],
    aoi_gdf: Any,
    sites_gdf: Any,
    profiles_df: Any,
    metadata: Dict[str, Any],
    show: bool = False,
) -> None:
    """Étape 4 : génère toutes les figures PNG scientifiques (RGB/IRC, 12 indices, grille 3x4, territoriale)."""
    plot_rgb_quality_control(bands_dict, profile, aoi_gdf=aoi_gdf, metadata=metadata, show=show)
    for idx_name in INDICES_ORDER:
        plot_index_map_and_histogram(
            idx_name, indices[idx_name], profile, aoi_gdf=aoi_gdf, metadata=metadata, show=show
        )
    plot_indices_grid_3x4(indices, profile, aoi_gdf=aoi_gdf, metadata=metadata, show=show)
    plot_territorial_analysis(
        bands_dict, profile, aoi_gdf=aoi_gdf, sites_gdf=sites_gdf,
        profiles_df=profiles_df, metadata=metadata, show=show,
    )


def export(
    indices: Dict[str, Any],
    profile: Dict[str, Any],
    stats_df: Any,
    profiles_df: Any,
    metadata: Dict[str, Any],
    zone_name: str,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Étape 5 : exporte les 12 GeoTIFF et les tableaux CSV."""
    return export_all(
        indices=indices,
        profile=profile,
        stats_df=stats_df,
        profiles_df=profiles_df,
        metadata=metadata,
        zone_name=zone_name,
        verbose=verbose,
    )


def run_pipeline(
    commune_name: Optional[str] = COMMUNE_NAME,
    country: Optional[str] = COUNTRY_NAME,
    code_insee: Optional[str] = None,
    custom_aoi_path: Optional[str] = None,
    custom_aoi_layer: Optional[str] = None,
    custom_bbox_wgs84: Optional[Sequence[float]] = None,
    zone_label: Optional[str] = None,
    target_crs: Optional[str] = DEFAULT_TARGET_CRS_MODE,
    max_cloud_cover: float = MAX_CLOUD_COVER,
    season_start: Optional[str] = None,
    season_end: Optional[str] = None,
    use_dask: bool = USE_DASK_CHUNKING,
    force: bool = False,
) -> Dict[str, Any]:
    """Orchestre de bout en bout les 5 étapes du pipeline TP2 pour toute zone d'étude (France & international)."""
    try:
        create_project_structure(verbose=True)
        aoi_gdf, band_paths, metadata, resolved_zone = download(
            commune_name=commune_name,
            country=country,
            code_insee=code_insee,
            custom_aoi_path=custom_aoi_path,
            custom_aoi_layer=custom_aoi_layer,
            custom_bbox_wgs84=custom_bbox_wgs84,
            zone_label=zone_label,
            target_crs=target_crs,
            max_cloud_cover=max_cloud_cover,
            season_start=season_start,
            season_end=season_end,
            force=force,
            verbose=True,
        )
        bands_dict, profile, _ = preprocess(
            band_paths=band_paths, aoi_gdf=aoi_gdf, metadata=metadata, zone_name=resolved_zone, force=force, verbose=True
        )
        indices, stats_df = compute_indices(bands_dict, use_dask=use_dask, verbose=True)
        profiles_df, sites_gdf = extract_territorial_profiles(
            indices, profile, aoi_gdf=aoi_gdf, zone_name=resolved_zone
        )
        visualize(
            bands_dict, indices, profile, aoi_gdf, sites_gdf, profiles_df, metadata, show=False
        )
        exports = export(
            indices, profile, stats_df,
            profiles_df, metadata, zone_name=resolved_zone, verbose=True,
        )
        print(f"\nPipeline TP2 terminé avec succès pour : {resolved_zone}.\n")
        return exports
    except Exception as exc:
        logger.exception("Échec du pipeline TP2 : %s", exc)
        raise


def main() -> None:
    """Point d'entrée CLI pour exécuter tout le TP2 en ligne de commande (France, Bénin, international)."""
    parser = argparse.ArgumentParser(description="TP2 – Indices de télédétection Sentinel-2 (international).")
    parser.add_argument("--commune", default=COMMUNE_NAME, help="Nom de la commune/ville (ex. Rennes, Cotonou, Parakou, Dakar)")
    parser.add_argument("--country", default=COUNTRY_NAME, help="Pays de la zone d'étude (ex. France, Bénin, Sénégal, Canada)")
    parser.add_argument("--insee", default=None, help="Code INSEE (France uniquement, ex. 44109)")
    parser.add_argument("--crs", default=DEFAULT_TARGET_CRS_MODE, help="CRS cible ('AUTO' = EPSG:2154 en France, UTM local ailleurs)")
    parser.add_argument("--season-start", default=None, help="Début fenêtre saisonnière MM-DD (ex. 11-01 pour saison sèche au Bénin)")
    parser.add_argument("--season-end", default=None, help="Fin fenêtre saisonnière MM-DD (ex. 03-31)")
    parser.add_argument("--max-clouds", type=float, default=MAX_CLOUD_COVER, help="Couverture nuageuse maximale en %% (défaut : 10)")
    parser.add_argument("--aoi", default=None, help="Chemin vers un fichier vecteur personnalisé (.gpkg/.geojson/.shp/.kml)")
    parser.add_argument("--aoi-layer", default=None, help="Nom de la couche (si --aoi est un GeoPackage multi-couches)")
    parser.add_argument(
        "--bbox", nargs=4, type=float, default=None,
        metavar=("LON_MIN", "LAT_MIN", "LON_MAX", "LAT_MAX"),
        help="Emprise rectangulaire WGS84",
    )
    parser.add_argument("--label", default=None, help="Nom personnalisé de la zone d'étude (pour --aoi ou --bbox)")
    parser.add_argument("--chunked", action="store_true", help="Activer le calcul parallèle par blocs Dask/xarray")
    parser.add_argument("--force", action="store_true", help="Forcer le retéléchargement sans utiliser le cache")
    args = parser.parse_args()

    run_pipeline(
        commune_name=args.commune,
        country=args.country,
        code_insee=args.insee,
        custom_aoi_path=args.aoi,
        custom_aoi_layer=args.aoi_layer,
        custom_bbox_wgs84=args.bbox,
        zone_label=args.label,
        target_crs=args.crs,
        max_cloud_cover=args.max_clouds,
        season_start=args.season_start,
        season_end=args.season_end,
        use_dask=args.chunked,
        force=args.force,
    )


if __name__ == "__main__":
    main()
