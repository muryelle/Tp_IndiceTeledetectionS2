# -*- coding: utf-8 -*-
"""Calcul des 12 indices spectraux Sentinel-2, statistiques descriptives, corrélations et profils territoriaux.

Tous les calculs utilisent exclusivement les 7 bandes Sentinel-2 en réflectance de surface [0, 1] :
B02 (Blue), B03 (Green), B04 (Red), B05 (Red Edge), B08 (NIR), B11 (SWIR1), B12 (SWIR2).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio.features import geometry_mask
from scipy.ndimage import uniform_filter
from shapely.geometry import Point

from scripts.config import (
    COMMUNE_NAME,
    DASK_CHUNK_SIZE,
    LOG_FILE,
    LOG_LEVEL,
    TARGET_CRS,
    TERRITORIAL_SITES,
    WGS84_CRS,
    slugify_zone,
)
from scripts.logging_utils import get_logger

logger = get_logger(__name__, level=LOG_LEVEL, log_file=LOG_FILE)

# Ordre canonique des 12 indices (correspondant à la progression du TP et à la grille 3x4)
INDICES_ORDER: List[str] = [
    "NDVI",
    "SAVI",
    "EVI",
    "GNDVI",
    "ARVI",
    "NDWI",
    "NDMI",
    "MSAVI",
    "NDBI",
    "NDRE",
    "BAI",
    "SATVI",
]

# Métadonnées scientifiques, cartographiques et pédagogiques des 12 indices
INDICES_METADATA: Dict[str, Dict[str, Any]] = {
    "NDVI": {
        "full_name": "Normalized Difference Vegetation Index",
        "french_name": "Indice de Végétation par Différence Normalisée",
        "authors": "Rouse et al. (1974)",
        "type": "Végétation",
        "domain": "Biomasse végétale, couvert chlorophyllien, phénologie",
        "bands": "B08 (NIR), B04 (Red)",
        "formula_text": "(NIR - Red) / (NIR + Red)",
        "typical_range": "[-1 ; +1] (végétation active : 0,2 à 0,9)",
        "limits": "Saturation sur forte biomasse (LAI > 3), sensible au sol nu et aux aérosols",
        "cmap": "RdYlGn",
        "vmin": -0.2,
        "vmax": 0.9,
        "unit": "sans unité",
    },
    "SAVI": {
        "full_name": "Soil Adjusted Vegetation Index",
        "french_name": "Indice de Végétation Ajusté au Sol",
        "authors": "Huete (1988)",
        "type": "Végétation / Sol",
        "domain": "Végétation clairsemée, parcelles agricoles partiellement couvertes",
        "bands": "B08 (NIR), B04 (Red) ; L = 0,5",
        "formula_text": "((NIR - Red) / (NIR + Red + 0.5)) * 1.5",
        "typical_range": "[-1 ; +1] (végétation : 0,15 à 0,75)",
        "limits": "Paramètre L fixe (0,5) non optimal pour tous les taux de recouvrement",
        "cmap": "YlGn",
        "vmin": -0.1,
        "vmax": 0.75,
        "unit": "sans unité",
    },
    "EVI": {
        "full_name": "Enhanced Vegetation Index",
        "french_name": "Indice de Végétation Amélioré",
        "authors": "Huete et al. (2002)",
        "type": "Végétation",
        "domain": "Forêts denses, canopées à fort LAI, suivi écosystémique",
        "bands": "B08 (NIR), B04 (Red), B02 (Blue)",
        "formula_text": "2.5 * ((NIR - Red) / (NIR + 6*Red - 7.5*Blue + 1))",
        "typical_range": "Plage utile [-1 ; +1] (non borné ; forêt dense : 0,5 à 0,8)",
        "limits": "Sensible à la topographie et aux surfaces très réfléchissantes/bleues (instabilité dénominateur)",
        "cmap": "YlGn",
        "vmin": -0.1,
        "vmax": 0.85,
        "unit": "sans unité",
    },
    "GNDVI": {
        "full_name": "Green Normalized Difference Vegetation Index",
        "french_name": "Indice de Végétation Vert Normalisé",
        "authors": "Gitelson et al. (1996)",
        "type": "Végétation / Chlorophylle",
        "domain": "Teneur en chlorophylle, stress azoté agricole, maturité culturale",
        "bands": "B08 (NIR), B03 (Green)",
        "formula_text": "(NIR - Green) / (NIR + Green)",
        "typical_range": "[-1 ; +1] (végétation saine : 0,3 à 0,85)",
        "limits": "Moins sensible aux couverts très ouverts que le NDVI, sensible au fond de sol humide",
        "cmap": "Greens",
        "vmin": 0.0,
        "vmax": 0.85,
        "unit": "sans unité",
    },
    "ARVI": {
        "full_name": "Atmospherically Resistant Vegetation Index",
        "french_name": "Indice de Végétation Résistant à l'Atmosphère",
        "authors": "Kaufman & Tanré (1992)",
        "type": "Végétation / Atmosphère",
        "domain": "Milieux urbains pollués, brume sèche, forte charge en aérosols",
        "bands": "B08 (NIR), B04 (Red), B02 (Blue)",
        "formula_text": "(NIR - (2*Red - Blue)) / (NIR + (2*Red - Blue))",
        "typical_range": "Plage utile [-1 ; +1] (non borné ; végétation : 0,2 à 0,8)",
        "limits": "Sensible à la qualité de la correction atmosphérique du bleu (B02) et aux sols très clairs",
        "cmap": "RdYlGn",
        "vmin": -0.3,
        "vmax": 0.85,
        "unit": "sans unité",
    },
    "NDWI": {
        "full_name": "Normalized Difference Water Index (McFeeters)",
        "french_name": "Indice d'Eau par Différence Normalisée",
        "authors": "McFeeters (1996)",
        "type": "Eau",
        "domain": "Détection des plans d'eau, rivières, étangs, zones inondées",
        "bands": "B03 (Green), B08 (NIR)",
        "formula_text": "(Green - NIR) / (Green + NIR)",
        "typical_range": "[-1 ; +1] (eau : > 0,0 à +0,6)",
        "limits": "Confusion possible avec le bâti sombre/ombres urbaines (préférer MNDWI en ville très dense)",
        "cmap": "BrBG",
        "vmin": -0.7,
        "vmax": 0.4,
        "unit": "sans unité",
    },
    "NDMI": {
        "full_name": "Normalized Difference Moisture Index",
        "french_name": "Indice d'Humidité de la Végétation",
        "authors": "Gao (1996) / Wilson & Sader (2002)",
        "type": "Humidité / Stress hydrique",
        "domain": "Teneur en eau foliaire, sécheresse agricole et forestière",
        "bands": "B08 (NIR), B11 (SWIR1)",
        "formula_text": "(NIR - SWIR1) / (NIR + SWIR1)",
        "typical_range": "[-1 ; +1] (végétation hydratée : 0,2 à 0,6 ; eau/saturé : > 0,2)",
        "limits": "Résolution native SWIR1 à 20 m (mixage spectral en bordure), opposé exact du NDBI",
        "cmap": "RdBu",
        "vmin": -0.4,
        "vmax": 0.5,
        "unit": "sans unité",
    },
    "MSAVI": {
        "full_name": "Modified Soil Adjusted Vegetation Index (MSAVI2)",
        "french_name": "Indice de Végétation Ajusté au Sol Modifié",
        "authors": "Qi et al. (1994)",
        "type": "Végétation / Sol",
        "domain": "Semis précoces, friches, parcelles agricoles à fort sol nu",
        "bands": "B08 (NIR), B04 (Red)",
        "formula_text": "(2*NIR + 1 - sqrt((2*NIR + 1)^2 - 8*(NIR - Red))) / 2",
        "typical_range": "[-1 ; +1] (végétation : 0,2 à 0,85)",
        "limits": "Formule non linéaire sensible au bruit radiométrique sur réflectances très faibles",
        "cmap": "YlGn",
        "vmin": -0.1,
        "vmax": 0.85,
        "unit": "sans unité",
    },
    "NDBI": {
        "full_name": "Normalized Difference Built-up Index",
        "french_name": "Indice de Bâti par Différence Normalisée",
        "authors": "Zha et al. (2003)",
        "type": "Urbanisation / Bâti",
        "domain": "Cartographie de l'artificialisation, tissus urbains, zones d'activités",
        "bands": "B11 (SWIR1), B08 (NIR)",
        "formula_text": "(SWIR1 - NIR) / (SWIR1 + NIR)",
        "typical_range": "[-1 ; +1] (bâti / sol sec : 0,0 à +0,4)",
        "limits": "Confusion forte entre bâti et sols nus secs (ex. parcelles moissonnées) ; NDBI = -NDMI",
        "cmap": "RdYlBu_r",
        "vmin": -0.5,
        "vmax": 0.4,
        "unit": "sans unité",
    },
    "NDRE": {
        "full_name": "Normalized Difference Red Edge Index",
        "french_name": "Indice Red Edge par Différence Normalisée",
        "authors": "Barnes et al. (2000) / Gitelson & Merzlyak (1994)",
        "type": "Végétation / Red Edge",
        "domain": "Agriculture de précision, chlorophylle dense, stress foliaire précoce",
        "bands": "B08 (NIR), B05 (Red Edge 1)",
        "formula_text": "(NIR - RedEdge) / (NIR + RedEdge)",
        "typical_range": "[-1 ; +1] (couvert sain : 0,4 à 0,75)",
        "limits": "Bande B05 native à 20 m (moins fine sur petits objets urbains), moins performant sur sol nu",
        "cmap": "YlGn",
        "vmin": -0.1,
        "vmax": 0.7,
        "unit": "sans unité",
    },
    "BAI": {
        "full_name": "Burn Area Index",
        "french_name": "Indice des Zones Brûlées",
        "authors": "Chuvieco et al. (2002)",
        "type": "Incendies / Surfaces sombres",
        "domain": "Détection des surfaces incendiées et cendres/charbons post-feu",
        "bands": "B04 (Red), B08 (NIR)",
        "formula_text": "1 / ((0.1 - Red)^2 + (0.06 - NIR)^2)",
        "typical_range": "]0 ; +∞[ (sans seuil fixe ; brûlis souvent > 100 ; faux positifs eau/bâti sombre)",
        "limits": "Non borné, très sensible aux surfaces sombres (eau, ombres urbaines, toitures ardoise)",
        "cmap": "inferno",
        "vmin": 0.0,
        "vmax": 200.0,
        "unit": "sans unité",
    },
    "SATVI": {
        "full_name": "Soil-Adjusted Total Vegetation Index",
        "french_name": "Indice de Végétation Totale Ajusté au Sol",
        "authors": "Marsett et al. (2006)",
        "type": "Végétation totale / Sols & Résidus",
        "domain": "Couvert végétal vivant + sénescent (chaumes, résidus secs, prairies sèches)",
        "bands": "B11 (SWIR1), B04 (Red), B12 (SWIR2)",
        "formula_text": "((SWIR1 - Red) / (SWIR1 + Red + 0.5)) * 1.5 - (SWIR2 / 2)",
        "typical_range": "[-1,5 ; +1,0] (sans seuil fixe ; végétation totale : 0,15 à 0,5)",
        "limits": "Résolution SWIR à 20 m ; sensible à l'humidité de surface et aux minéraux argileux/toitures",
        "cmap": "viridis",
        "vmin": -0.05,
        "vmax": 0.35,
        "unit": "sans unité",
    },
}


def _safe_divide(num: np.ndarray, den: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Division flottante sécurisée : retourne np.nan là où le dénominateur est proche de zéro."""
    result = np.full(num.shape, np.nan, dtype=np.float32)
    valid = np.isfinite(num) & np.isfinite(den) & (np.abs(den) > eps)
    result[valid] = (num[valid] / den[valid]).astype(np.float32)
    return result


def compute_ndvi(bands: Dict[str, np.ndarray]) -> np.ndarray:
    """NDVI = (NIR - Red) / (NIR + Red) -> B08, B04."""
    nir, red = bands["B08"], bands["B04"]
    return _safe_divide(nir - red, nir + red)


def compute_savi(bands: Dict[str, np.ndarray], L: float = 0.5) -> np.ndarray:
    """SAVI = ((NIR - Red) / (NIR + Red + L)) * (1 + L), L = 0.5 -> B08, B04."""
    nir, red = bands["B08"], bands["B04"]
    return _safe_divide(nir - red, nir + red + L) * np.float32(1.0 + L)


def compute_evi(bands: Dict[str, np.ndarray]) -> np.ndarray:
    """EVI = 2.5 * ((NIR - Red) / (NIR + 6*Red - 7.5*Blue + 1)) -> B08, B04, B02."""
    nir, red, blue = bands["B08"], bands["B04"], bands["B02"]
    denom = nir + 6.0 * red - 7.5 * blue + 1.0
    evi = np.float32(2.5) * _safe_divide(nir - red, denom)
    # Écrêtage léger uniquement des valeurs non physiques extrêmes liées à denom ~ 0
    return np.where(np.isfinite(evi), np.clip(evi, -1.5, 1.5), np.nan).astype(np.float32)


def compute_gndvi(bands: Dict[str, np.ndarray]) -> np.ndarray:
    """GNDVI = (NIR - Green) / (NIR + Green) -> B08, B03."""
    nir, green = bands["B08"], bands["B03"]
    return _safe_divide(nir - green, nir + green)


def compute_arvi(bands: Dict[str, np.ndarray]) -> np.ndarray:
    """ARVI = (NIR - (2*Red - Blue)) / (NIR + (2*Red - Blue)) -> B08, B04, B02."""
    nir, red, blue = bands["B08"], bands["B04"], bands["B02"]
    rb = 2.0 * red - blue
    arvi = _safe_divide(nir - rb, nir + rb)
    return np.where(np.isfinite(arvi), np.clip(arvi, -1.5, 1.5), np.nan).astype(np.float32)


def compute_ndwi(bands: Dict[str, np.ndarray]) -> np.ndarray:
    """NDWI (McFeeters, 1996) = (Green - NIR) / (Green + NIR) -> B03, B08."""
    green, nir = bands["B03"], bands["B08"]
    return _safe_divide(green - nir, green + nir)


def compute_ndmi(bands: Dict[str, np.ndarray]) -> np.ndarray:
    """NDMI = (NIR - SWIR1) / (NIR + SWIR1) -> B08, B11."""
    nir, swir1 = bands["B08"], bands["B11"]
    return _safe_divide(nir - swir1, nir + swir1)


def compute_msavi(bands: Dict[str, np.ndarray]) -> np.ndarray:
    """MSAVI = (2*NIR + 1 - sqrt((2*NIR + 1)^2 - 8*(NIR - Red))) / 2 -> B08, B04."""
    nir, red = bands["B08"], bands["B04"]
    valid = np.isfinite(nir) & np.isfinite(red)
    result = np.full(nir.shape, np.nan, dtype=np.float32)
    term = 2.0 * nir[valid] + 1.0
    radicand = np.maximum(term**2 - 8.0 * (nir[valid] - red[valid]), 0.0)
    result[valid] = ((term - np.sqrt(radicand)) / 2.0).astype(np.float32)
    return result


def compute_ndbi(bands: Dict[str, np.ndarray]) -> np.ndarray:
    """NDBI = (SWIR1 - NIR) / (SWIR1 + NIR) -> B11, B08."""
    swir1, nir = bands["B11"], bands["B08"]
    return _safe_divide(swir1 - nir, swir1 + nir)


def compute_ndre(bands: Dict[str, np.ndarray]) -> np.ndarray:
    """NDRE = (NIR - RedEdge) / (NIR + RedEdge) -> B08, B05."""
    nir, red_edge = bands["B08"], bands["B05"]
    return _safe_divide(nir - red_edge, nir + red_edge)


def compute_bai(bands: Dict[str, np.ndarray]) -> np.ndarray:
    """BAI = 1 / ((0.1 - Red)^2 + (0.06 - NIR)^2) -> B04, B08."""
    red, nir = bands["B04"], bands["B08"]
    denom = (0.1 - red) ** 2 + (0.06 - nir) ** 2
    bai = _safe_divide(np.ones_like(red, dtype=np.float32), denom, eps=1e-7)
    # Plafonnement à 1000 uniquement pour éviter des infinis numériques si (Red, NIR) = (0.1, 0.06) exact
    return np.where(np.isfinite(bai), np.clip(bai, 0.0, 1000.0), np.nan).astype(np.float32)


def compute_satvi(bands: Dict[str, np.ndarray]) -> np.ndarray:
    """SATVI = ((SWIR1 - Red) / (SWIR1 + Red + 0.5)) * 1.5 - (SWIR2 / 2) -> B11, B04, B12."""
    swir1, red, swir2 = bands["B11"], bands["B04"], bands["B12"]
    term1 = _safe_divide(swir1 - red, swir1 + red + 0.5) * np.float32(1.5)
    return (term1 - (swir2 / np.float32(2.0))).astype(np.float32)


INDEX_FUNCTIONS = {
    "NDVI": compute_ndvi,
    "SAVI": compute_savi,
    "EVI": compute_evi,
    "GNDVI": compute_gndvi,
    "ARVI": compute_arvi,
    "NDWI": compute_ndwi,
    "NDMI": compute_ndmi,
    "MSAVI": compute_msavi,
    "NDBI": compute_ndbi,
    "NDRE": compute_ndre,
    "BAI": compute_bai,
    "SATVI": compute_satvi,
}


def compute_all_indices(bands: Dict[str, np.ndarray], verbose: bool = True) -> Dict[str, np.ndarray]:
    """Calcule les 12 indices spectraux Sentinel-2 dans l'ordre canonique (mode NumPy vectorisé)."""
    indices: Dict[str, np.ndarray] = {}
    for name in INDICES_ORDER:
        arr = INDEX_FUNCTIONS[name](bands)
        indices[name] = arr
        if verbose:
            valid = arr[np.isfinite(arr)]
            print(
                f"  - {name:<6} | médiane={np.median(valid):7.3f} | "
                f"moyenne={np.mean(valid):7.3f} | P05={np.percentile(valid, 5):7.3f} | "
                f"P95={np.percentile(valid, 95):7.3f}"
            )
    return indices


def compute_all_indices_chunked(
    bands: Dict[str, np.ndarray],
    chunk_size: int = DASK_CHUNK_SIZE,
    verbose: bool = False,
) -> Dict[str, np.ndarray]:
    """Calcule les 12 indices par blocs parallèles via `xarray` + `dask.array` pour grands rasters.

    Cette variante réduit le pic mémoire et parallélise le calcul par tuiles `(chunk_size, chunk_size)`
    lorsque la zone d'étude couvre un territoire étendu (département, région). Si `dask` ou `xarray`
    n'est pas installé, bascule automatiquement sur `compute_all_indices` (NumPy).

    Parameters
    ----------
    bands : dict[str, np.ndarray]
        Dictionnaire des 7 bandes Sentinel-2 en réflectance de surface [0, 1].
    chunk_size : int
        Taille de bloc Dask en pixels sur les axes `(y, x)` (défaut : 512).
    verbose : bool
        Affiche les statistiques clés pour chaque indice calculé.

    Returns
    -------
    dict[str, np.ndarray]
        Dictionnaire `{nom_indice: matrice float32}` numériquement équivalent à `compute_all_indices`.
    """
    try:
        import dask.array as da
        import xarray as xr
    except ImportError:  # pragma: no cover
        logger.warning("dask/xarray indisponible ; repli sur le calcul NumPy standard.")
        return compute_all_indices(bands, verbose=verbose)

    ds = xr.Dataset(
        {
            bname: (("y", "x"), da.from_array(arr.astype(np.float32), chunks=(chunk_size, chunk_size)))
            for bname, arr in bands.items()
        }
    )

    def _safe_div_da(num: xr.DataArray, den: xr.DataArray, eps: float = 1e-6) -> xr.DataArray:
        return xr.where(np.abs(den) > eps, num / den, np.nan).astype("float32")

    b02, b03, b04, b05, b08, b11, b12 = (
        ds["B02"], ds["B03"], ds["B04"], ds["B05"], ds["B08"], ds["B11"], ds["B12"]
    )
    rb = 2.0 * b04 - b02
    msavi_term = 2.0 * b08 + 1.0
    msavi_raw = msavi_term**2 - 8.0 * (b08 - b04)
    msavi_rad = xr.where(np.isfinite(msavi_raw), xr.where(msavi_raw > 0.0, msavi_raw, 0.0), np.nan)

    lazy_indices = xr.Dataset(
        {
            "NDVI": _safe_div_da(b08 - b04, b08 + b04),
            "SAVI": _safe_div_da(b08 - b04, b08 + b04 + 0.5) * 1.5,
            "EVI": (2.5 * _safe_div_da(b08 - b04, b08 + 6.0 * b04 - 7.5 * b02 + 1.0)).clip(-1.5, 1.5),
            "GNDVI": _safe_div_da(b08 - b03, b08 + b03),
            "ARVI": _safe_div_da(b08 - rb, b08 + rb).clip(-1.5, 1.5),
            "NDWI": _safe_div_da(b03 - b08, b03 + b08),
            "NDMI": _safe_div_da(b08 - b11, b08 + b11),
            "MSAVI": ((msavi_term - np.sqrt(msavi_rad)) / 2.0).astype("float32"),
            "NDBI": _safe_div_da(b11 - b08, b11 + b08),
            "NDRE": _safe_div_da(b08 - b05, b08 + b05),
            "BAI": _safe_div_da(
                xr.ones_like(b04), (0.1 - b04) ** 2 + (0.06 - b08) ** 2, eps=1e-7
            ).clip(0.0, 1000.0),
            "SATVI": (_safe_div_da(b11 - b04, b11 + b04 + 0.5) * 1.5 - (b12 / 2.0)).astype("float32"),
        }
    )

    computed = lazy_indices.compute()
    result: Dict[str, np.ndarray] = {}
    for name in INDICES_ORDER:
        arr = np.asarray(computed[name].values, dtype=np.float32)
        result[name] = arr
        if verbose:
            valid = arr[np.isfinite(arr)]
            print(
                f"  - {name:<6} (Dask) | médiane={np.median(valid):7.3f} | "
                f"moyenne={np.mean(valid):7.3f} | P05={np.percentile(valid, 5):7.3f} | "
                f"P95={np.percentile(valid, 95):7.3f}"
            )
    return result


def compute_indices_statistics(indices: Dict[str, np.ndarray]) -> pd.DataFrame:
    """Calcule les statistiques descriptives complètes pour chaque indice sur la zone d'étude."""
    rows = []
    for name in INDICES_ORDER:
        arr = indices[name]
        valid = arr[np.isfinite(arr)]
        meta = INDICES_METADATA[name]
        rows.append(
            {
                "Indice": name,
                "Type": meta["type"],
                "Bandes": meta["bands"],
                "Min": round(float(np.min(valid)), 4),
                "P05": round(float(np.percentile(valid, 5)), 4),
                "P25": round(float(np.percentile(valid, 25)), 4),
                "Mediane": round(float(np.median(valid)), 4),
                "Moyenne": round(float(np.mean(valid)), 4),
                "Ecart_type": round(float(np.std(valid)), 4),
                "P75": round(float(np.percentile(valid, 75)), 4),
                "P95": round(float(np.percentile(valid, 95)), 4),
                "Max": round(float(np.max(valid)), 4),
                "Pixels_valides": int(valid.size),
            }
        )
    return pd.DataFrame(rows)


def build_summary_table() -> pd.DataFrame:
    """Construit le tableau synthétique comparatif de la Partie 5."""
    rows = []
    for name in INDICES_ORDER:
        meta = INDICES_METADATA[name]
        rows.append(
            {
                "Indice": name,
                "Type": meta["type"],
                "Domaine d'application": meta["domain"],
                "Bandes": meta["bands"],
                "Valeurs usuelles": meta["typical_range"],
                "Limites": meta["limits"],
            }
        )
    return pd.DataFrame(rows)


def _pick_best_window_center(
    score: np.ndarray,
    valid_mask: np.ndarray,
    transform: Any,
    window_px: int = 15,
    avoid_centers: Optional[List[Tuple[float, float]]] = None,
    min_dist_m: float = 500.0,
) -> Tuple[float, float]:
    """Trouve le centre (x, y) maximisant la moyenne locale d'un score sur une fenêtre glissante."""
    v_float = valid_mask.astype(np.float32)
    clean_score = np.where(valid_mask & np.isfinite(score), score, 0.0).astype(np.float32)

    count_map = uniform_filter(v_float, size=window_px, mode="constant", cval=0.0)
    sum_map = uniform_filter(clean_score, size=window_px, mode="constant", cval=0.0)

    # Ne retenir que les fenêtres bien remplies (>= 50 % de pixels valides dans la commune)
    enough = count_map >= 0.5
    if not np.any(enough):
        enough = count_map > 0.1
    if not np.any(enough):
        enough = valid_mask

    mean_map = np.full(score.shape, -np.inf, dtype=np.float32)
    mean_map[enough] = sum_map[enough] / np.maximum(count_map[enough], 1e-6)

    # Écarter les zones déjà sélectionnées pour assurer la diversité spatiale
    if avoid_centers:
        h, w = score.shape
        rows_idx, cols_idx = np.indices((h, w))
        xs = transform.c + (cols_idx + 0.5) * transform.a
        ys = transform.f + (rows_idx + 0.5) * transform.e
        for ax, ay in avoid_centers:
            too_close = ((xs - ax) ** 2 + (ys - ay) ** 2) < (min_dist_m ** 2)
            mean_map[too_close] = -np.inf

    if not np.any(np.isfinite(mean_map)):
        # Repli sur le maximum global dans valid_mask sans contrainte de distance
        mean_map = np.where(valid_mask & np.isfinite(score), score, -np.inf)

    best_flat = int(np.argmax(mean_map))
    br, bc = divmod(best_flat, score.shape[1])
    cx = float(transform.c + (bc + 0.5) * transform.a)
    cy = float(transform.f + (br + 0.5) * transform.e)
    return cx, cy


def detect_territorial_sites_auto(
    indices: Dict[str, np.ndarray],
    profile: Dict[str, Any],
    aoi_gdf: gpd.GeoDataFrame,
    zone_name: str = "Zone d'étude",
) -> gpd.GeoDataFrame:
    """Détecte automatiquement 4 sites représentatifs (urbain, agricole, forêt, eau) dans toute zone d'étude."""
    crs = aoi_gdf.crs or TARGET_CRS
    aoi_union = (
        aoi_gdf.geometry.union_all()
        if hasattr(aoi_gdf.geometry, "union_all")
        else aoi_gdf.geometry.unary_union
    )
    minx, miny, maxx, maxy = aoi_gdf.total_bounds
    span_m = min(maxx - minx, maxy - miny)
    # Rayons et espacements adaptés à la taille de la commune/zone choisie
    base_buf = float(np.clip(span_m * 0.032, 80.0, 280.0))
    water_buf = float(np.clip(span_m * 0.018, 50.0, 150.0))
    min_dist = float(np.clip(span_m * 0.12, 250.0, 900.0))

    transform = profile["transform"]
    ndvi = indices["NDVI"]
    evi = indices["EVI"]
    ndwi = indices["NDWI"]
    ndmi = indices["NDMI"]
    ndbi = indices["NDBI"]
    valid = np.isfinite(ndvi) & np.isfinite(ndwi) & np.isfinite(ndbi) & np.isfinite(evi)

    chosen_centers: List[Tuple[float, float]] = []

    # 1. Plans d'eau / Zone humide (NDWI maximal sur fenêtre fine 5x5 pour capter rivières/retenues)
    water_score = ndwi
    wx, wy = _pick_best_window_center(water_score, valid, transform, window_px=5, min_dist_m=min_dist)
    chosen_centers.append((wx, wy))

    # 2. Centre urbain / Bâti dense :
    # Combine signature spectrale (NDBI - NDVI), texture urbaine locale (contraste bâti/voirie vs sol nu lisse),
    # continuité à méso-échelle (fenêtre 35x35 = 350 m) et pondération douce de centralité communale.
    h, w = ndvi.shape
    rows_idx, cols_idx = np.indices((h, w))
    xs = transform.c + (cols_idx + 0.5) * transform.a
    ys = transform.f + (rows_idx + 0.5) * transform.e
    centroid = aoi_union.centroid
    dist_center = np.hypot(xs - centroid.x, ys - centroid.y)
    sigma = max(span_m * 0.35, 1000.0)
    centrality_weight = np.exp(-0.5 * (dist_center / sigma) ** 2).astype(np.float32)

    # Texture locale (écart-type de NDVI sur 7x7) : élevée en tissu urbain hétérogène, faible sur sol nu uniforme
    ndvi_clean = np.where(valid, ndvi, 0.0).astype(np.float32)
    m1 = uniform_filter(ndvi_clean, size=7, mode="nearest")
    m2 = uniform_filter(ndvi_clean ** 2, size=7, mode="nearest")
    local_std = np.sqrt(np.maximum(m2 - m1 ** 2, 0.0))

    # Macro-densité de pixels artificialisés (NDBI > 0 et NDVI < 0.28) sur ~500 m
    urban_px = (valid & (ndwi < 0.05) & (ndvi < 0.28) & (ndbi > -0.02)).astype(np.float32)
    urban_density = uniform_filter(urban_px, size=41, mode="constant", cval=0.0)

    urban_mask = valid & (ndwi < 0.05) & (ndvi < 0.32)
    # Score combiné : densité urbaine continue + signature spectrale + texture + centralité
    urban_score = (
        1.5 * urban_density
        + 0.6 * np.clip(ndbi - ndvi, -0.5, 1.0)
        + 1.5 * np.clip(local_std, 0.0, 0.25)
    ) * (0.45 + 0.55 * centrality_weight)

    urban_win = min(35, max(11, min(h, w) // 4))
    ux, uy = _pick_best_window_center(
        urban_score, urban_mask if np.any(urban_mask) else valid, transform, window_px=urban_win,
        avoid_centers=chosen_centers, min_dist_m=min_dist,
    )
    chosen_centers.append((ux, uy))

    # 3. Zone forestière / Boisement dense (fort NDVI + EVI + NDMI)
    forest_mask = valid & (ndwi < -0.15) & (ndvi >= 0.55)
    if forest_mask.sum() < 100:
        forest_mask = valid & (ndwi < -0.10)
    forest_score = ndvi + evi + 0.5 * ndmi
    fx, fy = _pick_best_window_center(
        forest_score, forest_mask if np.any(forest_mask) else valid, transform, window_px=11,
        avoid_centers=chosen_centers, min_dist_m=min_dist,
    )
    chosen_centers.append((fx, fy))

    # 4. Zone agricole / Végétation modérée (NDVI intermédiaire ~0.42, hors eau)
    agri_mask = valid & (ndwi < -0.10) & (ndvi >= 0.22) & (ndvi <= 0.62)
    agri_score = 1.0 - np.abs(ndvi - 0.42)
    ax, ay = _pick_best_window_center(
        agri_score, agri_mask if np.any(agri_mask) else valid, transform, window_px=15,
        avoid_centers=chosen_centers, min_dist_m=min_dist,
    )

    specs = [
        (
            f"Centre urbain ({zone_name})",
            "Centre urbain",
            "Urbain dense",
            ux,
            uy,
            base_buf,
            "#d62728",
            f"Secteur artificialisé dense détecté automatiquement dans {zone_name} (NDBI élevé, NDVI faible).",
        ),
        (
            f"Zone agricole / mixte ({zone_name})",
            "Zone agricole",
            "Agricole / Mixte",
            ax,
            ay,
            base_buf,
            "#ff7f0e",
            f"Secteur de végétation intermédiaire / parcelles détecté automatiquement dans {zone_name}.",
        ),
        (
            f"Zone forestière / boisée ({zone_name})",
            "Zone forestière",
            "Forêt / Boisement",
            fx,
            fy,
            base_buf,
            "#2ca02c",
            f"Massif arboré ou couvert végétal dense détecté automatiquement dans {zone_name} (NDVI/EVI maximaux).",
        ),
        (
            f"Plans d'eau / zone humide ({zone_name})",
            "Plans d'eau",
            "Eau / Humide",
            wx,
            wy,
            water_buf,
            "#1f77b4",
            f"Surface en eau ou secteur le plus humide détecté automatiquement dans {zone_name} (NDWI maximal).",
        ),
    ]

    records = []
    for full_name, short_lbl, cat, cx, cy, buf, col, desc in specs:
        poly = Point(cx, cy).buffer(buf).intersection(aoi_union)
        records.append(
            {
                "site": full_name,
                "short_label": short_lbl,
                "category": cat,
                "buffer_m": round(buf, 0),
                "color": col,
                "description": desc,
                "center_x": cx,
                "center_y": cy,
                "geometry": poly,
            }
        )

    return gpd.GeoDataFrame(records, crs=crs)


def build_territorial_sites_gdf(
    aoi_gdf: gpd.GeoDataFrame,
    custom_sites: Optional[Dict[str, Dict[str, Any]]] = None,
) -> gpd.GeoDataFrame:
    """Crée une couche GeoDataFrame (CRS de la zone) des sites de référence découpés dans la zone d'étude."""
    crs = aoi_gdf.crs or TARGET_CRS
    aoi_union = (
        aoi_gdf.geometry.union_all()
        if hasattr(aoi_gdf.geometry, "union_all")
        else aoi_gdf.geometry.unary_union
    )
    sites_dict = custom_sites if custom_sites is not None else TERRITORIAL_SITES

    records = []
    for site_name, info in sites_dict.items():
        pt_wgs84 = gpd.GeoSeries([Point(info["lon"], info["lat"])], crs=WGS84_CRS)
        pt_proj = pt_wgs84.to_crs(crs).iloc[0]
        zone_poly = pt_proj.buffer(float(info["buffer_m"])).intersection(aoi_union)
        records.append(
            {
                "site": site_name,
                "short_label": info["short_label"],
                "category": info["category"],
                "buffer_m": info["buffer_m"],
                "color": info["color"],
                "description": info["description"],
                "center_x": pt_proj.x,
                "center_y": pt_proj.y,
                "geometry": zone_poly,
            }
        )

    return gpd.GeoDataFrame(records, crs=crs)


def extract_territorial_profiles(
    indices: Dict[str, np.ndarray],
    profile: Dict[str, Any],
    aoi_gdf: gpd.GeoDataFrame,
    zone_name: Optional[str] = None,
    custom_sites: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[pd.DataFrame, gpd.GeoDataFrame]:
    """Extrait les valeurs médianes des 12 indices pour 4 milieux types de la zone d'étude.

    - Pour Rennes (défaut) ou si `custom_sites` est fourni : utilise les sites nommés.
    - Pour toute autre commune ou emprise personnalisée : détecte automatiquement les 4 sites
      représentatifs (centre urbain, zone agricole, zone forestière, plans d'eau) à partir des indices.
    """
    gdf = aoi_gdf

    label = zone_name or (
        str(gdf["nom_commune"].iloc[0]) if "nom_commune" in gdf.columns else COMMUNE_NAME
    )
    slug = slugify_zone(label)

    if custom_sites is not None:
        sites_gdf = build_territorial_sites_gdf(gdf, custom_sites=custom_sites)
    elif slug == "rennes":
        candidate = build_territorial_sites_gdf(gdf, custom_sites=TERRITORIAL_SITES)
        if all((not geom.is_empty) and geom.area > 0 for geom in candidate.geometry):
            sites_gdf = candidate
        else:
            sites_gdf = detect_territorial_sites_auto(indices, profile, gdf, zone_name=label)
    else:
        sites_gdf = detect_territorial_sites_auto(indices, profile, gdf, zone_name=label)

    height, width = profile["height"], profile["width"]
    transform = profile["transform"]

    rows = []
    for _, site_row in sites_gdf.iterrows():
        inside_site = geometry_mask(
            geometries=[site_row.geometry],
            out_shape=(height, width),
            transform=transform,
            invert=True,
        )
        record: Dict[str, Any] = {
            "Site": site_row["short_label"],
            "Nom_complet": site_row["site"],
            "Type_espace": site_row["category"],
            "Nb_pixels": int(inside_site.sum()),
        }
        for idx_name in INDICES_ORDER:
            vals = indices[idx_name][inside_site]
            vals = vals[np.isfinite(vals)]
            record[idx_name] = round(float(np.median(vals)), 4) if vals.size > 0 else np.nan
        rows.append(record)

    return pd.DataFrame(rows), sites_gdf
