# -*- coding: utf-8 -*-
"""Génération des figures scientifiques et cartes thématiques haute résolution.

Fonctions principales :
- plot_rgb_quality_control : composition RGB vraies couleurs (B04-B03-B02) et IRC (B08-B04-B03)
- plot_index_map_and_histogram : carte thématique + histogramme annoté pour chaque indice
- plot_indices_grid_3x4 : grille comparative 3 colonnes x 4 lignes des 12 indices
- plot_territorial_analysis : localisation des 4 milieux types + profils comparatifs des indices
- plot_threshold_classification : carte thématique de classification exploratoire par seuillage
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from scripts.config import COMMUNE_NAME, get_zone_paths
from scripts.indices import INDICES_METADATA, INDICES_ORDER

# Style graphique scientifique propre et lisible
plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "#f8f9fa",
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.8,
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
    }
)


def get_raster_extent(profile: Dict[str, Any]) -> Tuple[float, float, float, float]:
    """Retourne l'emprise [left, right, bottom, top] en coordonnées EPSG:2154."""
    transform = profile["transform"]
    width = profile["width"]
    height = profile["height"]
    left = transform.c
    top = transform.f
    right = left + width * transform.a
    bottom = top + height * transform.e
    return (left, right, bottom, top)


def _crs_short_label(crs_obj: Any) -> str:
    """Retourne le code EPSG concis de la zone (ex. 'EPSG:2154', 'EPSG:32631')."""
    if crs_obj is None:
        return "EPSG:2154"
    if hasattr(crs_obj, "to_epsg"):
        epsg = crs_obj.to_epsg()
        if epsg is not None:
            return f"EPSG:{epsg}"
    return str(crs_obj)


def add_cartographic_elements(
    ax: plt.Axes,
    extent: Tuple[float, float, float, float],
    show_north: bool = True,
    compact: bool = False,
    crs_label: str = "EPSG:2154",
    pad_ratio: float = 0.06,
) -> None:
    """Ajoute marge cartographique, flèche du Nord, code EPSG et axes projetés (m)."""
    left, right, bottom, top = extent
    width = right - left
    height = top - bottom

    # Marge visuelle uniforme autour de l'emprise de la zone d'étude
    pad_x = width * pad_ratio
    pad_y = height * pad_ratio
    p_left, p_right = left - pad_x, right + pad_x
    p_bottom, p_top = bottom - pad_y, top + pad_y
    p_width = p_right - p_left
    p_height = p_top - p_bottom
    ax.set_xlim(p_left, p_right)
    ax.set_ylim(p_bottom, p_top)

    fontsize = 8 if not compact else 6.5

    # Flèche du Nord en haut à gauche
    if show_north:
        nx = p_left + 0.055 * p_width
        ny = p_top - 0.12 * p_height
        ax.annotate(
            "N",
            xy=(nx, ny + 0.06 * p_height),
            xytext=(nx, ny),
            ha="center",
            va="center",
            fontsize=9.5 if not compact else 7.5,
            fontweight="bold",
            color="#111111",
            arrowprops=dict(facecolor="#111111", width=2.2 if not compact else 1.5, headwidth=7 if not compact else 5),
            zorder=7,
        )

    # Code EPSG de la zone dans le coin inférieur droit
    if crs_label:
        ax.text(
            0.975,
            0.025,
            crs_label,
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=fontsize,
            fontweight="bold",
            color="#222222",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.82, edgecolor="#cccccc", linewidth=0.6),
            zorder=7,
        )

    # Formatage des coordonnées projetées en mètres (sans notation scientifique)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=4 if not compact else 3))
    ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=5 if not compact else 4))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}".replace(",", " ")))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y:,.0f}".replace(",", " ")))
    ax.tick_params(axis="both", labelsize=7.5 if not compact else 6.2)
    if not compact:
        ax.set_xlabel("X (m)", fontsize=8.5)
        ax.set_ylabel("Y (m)", fontsize=8.5)
    ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.45, color="#777777")


def build_rgb_composite(
    bands: Dict[str, np.ndarray],
    band_triplet: Tuple[str, str, str] = ("B04", "B03", "B02"),
    p_low: float = 2.0,
    p_high: float = 98.0,
    gamma: float = 0.92,
) -> np.ndarray:
    """Construit une image composite RGBA [0, 1] avec étirement linéaire par percentiles et correction gamma."""
    r_b, g_b, b_b = band_triplet
    channels = []
    valid_mask = np.isfinite(bands[r_b]) & np.isfinite(bands[g_b]) & np.isfinite(bands[b_b])

    for bname in (r_b, g_b, b_b):
        arr = bands[bname]
        vals = arr[valid_mask]
        lo, hi = np.percentile(vals, [p_low, p_high])
        stretched = np.clip((arr - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        stretched = np.power(stretched, gamma)
        stretched = np.where(valid_mask, stretched, 1.0)
        channels.append(stretched)

    alpha = np.where(valid_mask, 1.0, 0.0)
    rgba = np.dstack(channels + [alpha]).astype(np.float32)
    return rgba


def _resolve_figures_dir(metadata: Optional[Dict[str, Any]], save_path: Optional[Path], filename: str) -> Path:
    if save_path is not None:
        return save_path
    zone_name = (metadata or {}).get("zone_name", COMMUNE_NAME)
    return get_zone_paths(zone_name)["figures_dir"] / filename


def plot_rgb_quality_control(
    bands: Dict[str, np.ndarray],
    profile: Dict[str, Any],
    aoi_gdf: gpd.GeoDataFrame,
    metadata: Optional[Dict[str, Any]] = None,
    save_path: Optional[Path] = None,
    show: bool = True,
) -> Optional[plt.Figure]:
    """Affiche et sauvegarde la planche de contrôle qualité RGB (B04-B03-B02) et IRC (B08-B04-B03)."""
    gdf = aoi_gdf
    extent = get_raster_extent(profile)
    rgb = build_rgb_composite(bands, ("B04", "B03", "B02"))
    irc = build_rgb_composite(bands, ("B08", "B04", "B03"))

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.8), dpi=150)

    for ax, img, title in [
        (axes[0], rgb, "RGB (B04, B03, B02)"),
        (axes[1], irc, "IRC (B08, B04, B03)"),
    ]:
        ax.imshow(img, extent=extent, origin="upper")
        gdf.boundary.plot(ax=ax, color="#111111", linewidth=1.3, zorder=5)
        add_cartographic_elements(ax, extent, crs_label=_crs_short_label(profile.get("crs")))
        ax.set_title(title, fontsize=11.5, pad=8)

    plt.tight_layout()

    out = _resolve_figures_dir(metadata, save_path, "controle_qualite_rgb_irc.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=250, bbox_inches="tight")
    if show:
        plt.show()
        plt.close(fig)
        return None
    plt.close(fig)
    return fig


def plot_index_map_and_histogram(
    index_name: str,
    index_array: np.ndarray,
    profile: Dict[str, Any],
    aoi_gdf: gpd.GeoDataFrame,
    metadata: Optional[Dict[str, Any]] = None,
    save_path: Optional[Path] = None,
    show: bool = True,
) -> Optional[plt.Figure]:
    """Produit la figure scientifique complète d'un indice : carte thématique (gauche) + histogramme (droite)."""
    gdf = aoi_gdf
    meta = INDICES_METADATA[index_name]
    extent = get_raster_extent(profile)
    valid = index_array[np.isfinite(index_array)]

    vmin = meta["vmin"]
    vmax = meta["vmax"]
    cmap = plt.get_cmap(meta["cmap"]).copy()
    cmap.set_bad(color="#f0f0f0", alpha=0.0)

    mean_v = float(np.mean(valid))
    med_v = float(np.median(valid))
    std_v = float(np.std(valid))
    p05_v = float(np.percentile(valid, 5))
    p95_v = float(np.percentile(valid, 95))

    fig, (ax_map, ax_hist) = plt.subplots(
        1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": [1.35, 1.0]}, dpi=150
    )

    # --- Panneau gauche : Carte thématique ---
    im = ax_map.imshow(
        index_array,
        extent=extent,
        origin="upper",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )
    gdf.boundary.plot(ax=ax_map, color="#1a1a1a", linewidth=1.2, zorder=5)
    add_cartographic_elements(ax_map, extent, crs_label=_crs_short_label(profile.get("crs")))

    cbar = fig.colorbar(im, ax=ax_map, fraction=0.042, pad=0.03, extend="both")
    cbar.set_label(index_name, fontsize=10, fontweight="bold")
    ax_map.set_title(index_name, fontsize=12, pad=8)

    # --- Panneau droit : Histogramme de distribution ---
    # Pour BAI (non borné à forte asymétrie), on filtre l'affichage d'histogramme sur [0, P99]
    if index_name == "BAI":
        hi_hist = min(float(np.percentile(valid, 99)), 400.0)
        hist_vals = valid[(valid >= 0) & (valid <= hi_hist)]
        hist_range = (0.0, hi_hist)
    else:
        lo_hist = max(float(np.percentile(valid, 0.5)), vmin - 0.15)
        hi_hist = min(float(np.percentile(valid, 99.5)), vmax + 0.15)
        hist_vals = valid[(valid >= lo_hist) & (valid <= hi_hist)]
        hist_range = (lo_hist, hi_hist)

    n_bins = 60
    counts, bins, patches = ax_hist.hist(
        hist_vals,
        bins=n_bins,
        range=hist_range,
        density=True,
        edgecolor="white",
        linewidth=0.35,
        alpha=0.88,
    )
    # Colorier chaque barre selon la palette cartographique de l'indice
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    for center, patch in zip(bin_centers, patches):
        patch.set_facecolor(cmap(norm(center)))

    ax_hist.axvline(mean_v, color="#d62728", linestyle="--", linewidth=1.8, label=f"Moyenne : {mean_v:.3f}")
    ax_hist.axvline(med_v, color="#111111", linestyle="-", linewidth=1.8, label=f"Médiane : {med_v:.3f}")
    ax_hist.axvspan(p05_v, p95_v, color="#888888", alpha=0.12, label=f"P05–P95 : [{p05_v:.2f} ; {p95_v:.2f}]")

    stats_text = (
        f"Statistiques (n = {valid.size:,} px)\n"
        f"Moyenne : {mean_v:.3f}\n"
        f"Médiane : {med_v:.3f}\n"
        f"Écart-type : {std_v:.3f}\n"
        f"P05 / P95 : {p05_v:.2f} / {p95_v:.2f}"
    )
    ax_hist.text(
        0.97,
        0.96,
        stats_text,
        transform=ax_hist.transAxes,
        ha="right",
        va="top",
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#cccccc", alpha=0.92),
    )

    ax_hist.set_title(f"Histogramme ({index_name})", fontsize=11.5, pad=8)
    ax_hist.set_xlabel(index_name)
    ax_hist.set_ylabel("Densité")
    ax_hist.legend(loc="upper left", fontsize=8.5, framealpha=0.9)
    ax_hist.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)

    plt.tight_layout()

    out = _resolve_figures_dir(metadata, save_path, f"indice_{index_name}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, bbox_inches="tight")
    if show:
        plt.show()
        plt.close(fig)
        return None
    plt.close(fig)
    return fig


def plot_indices_grid_3x4(
    indices: Dict[str, np.ndarray],
    profile: Dict[str, Any],
    aoi_gdf: gpd.GeoDataFrame,
    metadata: Optional[Dict[str, Any]] = None,
    save_path: Optional[Path] = None,
    show: bool = True,
) -> Optional[plt.Figure]:
    """Crée une planche comparative de 3 colonnes x 4 lignes montrant les 12 indices côte à côte."""
    gdf = aoi_gdf
    extent = get_raster_extent(profile)
    fig, axes = plt.subplots(4, 3, figsize=(16.5, 20.0), dpi=150)
    axes_flat = axes.ravel()

    for i, name in enumerate(INDICES_ORDER):
        ax = axes_flat[i]
        meta = INDICES_METADATA[name]
        arr = indices[name]
        cmap = plt.get_cmap(meta["cmap"]).copy()
        cmap.set_bad(color="#f0f0f0", alpha=0.0)

        im = ax.imshow(
            arr,
            extent=extent,
            origin="upper",
            cmap=cmap,
            vmin=meta["vmin"],
            vmax=meta["vmax"],
            interpolation="nearest",
        )
        gdf.boundary.plot(ax=ax, color="#1a1a1a", linewidth=0.9, zorder=5)
        add_cartographic_elements(
            ax, extent, show_north=(i == 0), compact=True, crs_label=_crs_short_label(profile.get("crs"))
        )

        cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.02, extend="both")
        cbar.ax.tick_params(labelsize=7.5)

        ax.set_title(name, fontsize=11, fontweight="bold", pad=5)

    plt.tight_layout()

    out = _resolve_figures_dir(metadata, save_path, "comparaison_grille_3x4.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=250, bbox_inches="tight")
    if show:
        plt.show()
        plt.close(fig)
        return None
    plt.close(fig)
    return fig


def plot_territorial_analysis(
    bands: Dict[str, np.ndarray],
    profile: Dict[str, Any],
    aoi_gdf: gpd.GeoDataFrame,
    sites_gdf: gpd.GeoDataFrame,
    profiles_df: pd.DataFrame,
    metadata: Optional[Dict[str, Any]] = None,
    save_path: Optional[Path] = None,
    show: bool = True,
) -> Optional[plt.Figure]:
    """Produit la figure d'interprétation territoriale : carte des 4 sites + profils spectraux comparés."""
    gdf = aoi_gdf
    extent = get_raster_extent(profile)
    rgb = build_rgb_composite(bands, ("B04", "B03", "B02"))

    fig, (ax_map, ax_bar) = plt.subplots(
        1, 2, figsize=(16.5, 7.2), gridspec_kw={"width_ratios": [1.15, 1.25]}, dpi=150
    )

    # Panneau gauche : localisation des 4 zones types sur RGB
    ax_map.imshow(rgb, extent=extent, origin="upper")
    gdf.boundary.plot(ax=ax_map, color="#111111", linewidth=1.3, zorder=4)

    mid_x = 0.5 * (extent[0] + extent[1])
    mid_y = 0.5 * (extent[2] + extent[3])
    for _, row in sites_gdf.iterrows():
        gpd.GeoSeries([row.geometry], crs=sites_gdf.crs).plot(
            ax=ax_map, facecolor=row["color"], edgecolor="white", alpha=0.45, linewidth=2.0, zorder=5
        )
        ax_map.scatter(
            row["center_x"],
            row["center_y"],
            s=55,
            color=row["color"],
            edgecolor="white",
            linewidth=1.5,
            zorder=6,
        )
        # Positionnement adaptatif de l'étiquette pour éviter tout débordement hors cadre
        dx = -95 if row["center_x"] > mid_x else 10
        dy = -18 if row["center_y"] < mid_y and row["short_label"] == "Plans d'eau" else (12 if row["center_y"] >= mid_y else 8)
        ax_map.annotate(
            row["short_label"],
            xy=(row["center_x"], row["center_y"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.8,
            fontweight="bold",
            color="#111111",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=row["color"], linewidth=1.4, alpha=0.94),
            zorder=7,
        )

    add_cartographic_elements(ax_map, extent, crs_label=_crs_short_label(profile.get("crs")))
    ax_map.set_title("Zones d'analyse territoriale", fontsize=11.5)

    # Panneau droit : profils médians des 11 indices bornés (hors BAI dont l'échelle va jusqu'à >200)
    selected_indices = ["NDVI", "SAVI", "EVI", "GNDVI", "ARVI", "NDRE", "NDMI", "SATVI", "NDBI", "NDWI", "MSAVI"]
    x = np.arange(len(selected_indices))
    bar_width = 0.19

    for i, (_, row) in enumerate(profiles_df.iterrows()):
        site_color = sites_gdf.loc[sites_gdf["short_label"] == row["Site"], "color"].iloc[0]
        vals = [row[idx] for idx in selected_indices]
        offset = (i - 1.5) * bar_width
        ax_bar.bar(
            x + offset,
            vals,
            width=bar_width,
            label=f"{row['Site']} (n={row['Nb_pixels']} px)",
            color=site_color,
            edgecolor="white",
            linewidth=0.5,
            alpha=0.9,
        )

    ax_bar.axhline(0, color="#333333", linewidth=1.0)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(selected_indices, rotation=30, ha="right", fontweight="bold")
    ax_bar.set_ylabel("Valeur médiane de l'indice")
    ax_bar.set_ylim(-0.75, 0.95)
    ax_bar.set_title("Profils médians par type d'espace", fontsize=11.5)
    ax_bar.legend(loc="upper right", fontsize=8.8, framealpha=0.95)
    ax_bar.grid(True, axis="y", linestyle="--", linewidth=0.45, alpha=0.55)

    plt.tight_layout()

    zone_slug = (metadata or {}).get("zone_slug", "rennes")
    out = _resolve_figures_dir(metadata, save_path, f"analyse_territoriale_{zone_slug}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=250, bbox_inches="tight")
    if show:
        plt.show()
        plt.close(fig)
        return None
    plt.close(fig)
    return fig


def plot_threshold_classification(
    cls_map: np.ndarray,
    profile: Dict[str, Any],
    aoi_gdf: gpd.GeoDataFrame,
    classes_summary: Optional[pd.DataFrame] = None,
    metadata: Optional[Dict[str, Any]] = None,
    save_path: Optional[Path] = None,
    show: bool = True,
) -> Optional[plt.Figure]:
    """Affiche et exporte la carte thématique issue de la classification exploratoire par seuillage."""
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch

    colors = ["#1f77b4", "#1b7837", "#a6d96a", "#d95f02"]
    default_labels = [
        "1. Eau",
        "2. Végétation dense",
        "3. Végétation clairsemée / modérée",
        "4. Sols nus / bâti / minéral",
    ]
    cmap = ListedColormap(colors)
    cmap.set_bad(color="#ffffff", alpha=0.0)
    norm = BoundaryNorm([0.5, 1.5, 2.5, 3.5, 4.5], cmap.N)

    extent = get_raster_extent(profile)
    fig, ax = plt.subplots(figsize=(10.5, 8.2), dpi=150)
    ax.imshow(
        cls_map,
        extent=extent,
        origin="upper",
        cmap=cmap,
        norm=norm,
        interpolation="nearest",
    )
    aoi_gdf.boundary.plot(ax=ax, color="#1a1a1a", linewidth=1.2, zorder=5)
    add_cartographic_elements(ax, extent, crs_label=_crs_short_label(profile.get("crs")))
    ax.set_title("Classification exploratoire par seuillage", fontsize=12, fontweight="bold", pad=8)

    handles = []
    for i, col in enumerate(colors):
        if classes_summary is not None and i < len(classes_summary):
            row = classes_summary.iloc[i]
            lbl = f"{row['Classe']} ({row['Part_%']:.1f} %)"
        else:
            lbl = default_labels[i]
        handles.append(Patch(facecolor=col, edgecolor="#333333", linewidth=0.5, label=lbl))

    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.09),
        ncol=2,
        fontsize=8.8,
        frameon=True,
        framealpha=0.95,
    )
    plt.tight_layout()

    out = _resolve_figures_dir(metadata, save_path, "classification_seuillage.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, bbox_inches="tight")
    if show:
        plt.show()
        plt.close(fig)
        return None
    plt.close(fig)
    return fig
