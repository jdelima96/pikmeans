from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from ase import Atoms
from ase.io import read
from matplotlib import rc
from matplotlib.colors import LogNorm
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.ticker import AutoMinorLocator, FormatStrFormatter, MultipleLocator
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances, pairwise_distances_argmin_min

AXIS_TO_INDEX = {"x": 0, "y": 1, "z": 2}
VEC_TO_INDEX = {"vx": 0, "vy": 1, "vz": 2}


# ===========================================================
# STYLE
# ===========================================================

#=========== plots configurations ===========
plt.rcdefaults()
plt.rcParams.update({
    # Figure properties
    "figure.figsize": [3.4, 2.55],

    # Font properties
    "font.family": "serif",
    "font.serif": ["STIXGeneral"],
    "font.size": 9,

    # Axes properties
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.formatter.use_locale": False,

    # X tick properties
    "xtick.top": False,
    "xtick.direction": "in",
    "xtick.minor.visible": False,
    "xtick.labelsize": 9,

    # Y tick properties
    "ytick.right": False,
    "ytick.direction": "in",
    "ytick.minor.visible": False,
    "ytick.labelsize": 9,

    # Line properties
    "lines.linewidth": 1.0,
    "lines.markersize": 3.0,

    # Legend properties
    "legend.framealpha": 1,
    "legend.frameon": True,
    "legend.fontsize": 8,
    "legend.borderaxespad": 0.8,
    "legend.shadow": False,
    "legend.fancybox": True,
    "legend.edgecolor": "grey",

})

column_width = 246 / 72.27  # conversion from pt to inch

colors = sns.color_palette("tab10") #colorblind, tab10


def add_panel_label(ax, label: str, x: float = -0.12, y: float = 1.08) -> None:
    if hasattr(ax, "text2D"):
        ax.text2D(
            x, y, label,
            transform=ax.transAxes,
            va="top",
            ha="left",
        )
    else:
        ax.text(
            x, y, label,
            transform=ax.transAxes,
            va="top",
            ha="left",
        )


def format_2d_axis(ax, xtics_minor: int = 2, ytics_minor: int = 2, major: int = 1) -> None:
    ax.xaxis.set_minor_locator(AutoMinorLocator(xtics_minor))
    ax.yaxis.set_minor_locator(AutoMinorLocator(ytics_minor))
    ax.yaxis.set_major_formatter(FormatStrFormatter(f'%.{major}f'))


def cluster_colormap(n_clusters: int):
    base = mpl.colormaps["turbo"].resampled(max(n_clusters, 1))
    colors = base(np.arange(max(n_clusters, 1)))
    return mpl.colors.ListedColormap(colors)


# ===========================================================
# PARSERS
# ===========================================================

def parse_axes(text: str) -> tuple[int, ...]:
    value = text.strip().lower().replace(",", "").replace(" ", "")
    if value in {"", "none"}:
        return ()
    invalid = sorted(set(value) - set("xyz"))
    if invalid:
        raise ValueError(f"Invalid axes: {invalid}")
    if len(value) != len(set(value)):
        raise ValueError(f"Repeated axes in {text!r}")
    return tuple(AXIS_TO_INDEX[ch] for ch in "xyz" if ch in value)


def parse_vec_string(text: str) -> tuple[int, ...]:
    tokens = text.lower().replace(",", " ").split()
    if not tokens or tokens == ["none"]:
        return ()
    invalid = [tok for tok in tokens if tok not in VEC_TO_INDEX]
    if invalid:
        raise ValueError(f"Invalid vectors: {invalid}")
    if len(tokens) != len(set(tokens)):
        raise ValueError(f"Repeated vectors in {text!r}")
    return tuple(VEC_TO_INDEX[tok] for tok in ("vx", "vy", "vz") if tok in tokens)


# ===========================================================
# BASIC HELPERS
# ===========================================================

def load_reference(path: str, frame: str) -> Atoms:
    try:
        index: int | str = int(frame)
    except ValueError:
        index = frame

    atoms = read(path, index=index)

    if not isinstance(atoms, Atoms):
        raise TypeError("Reading returned multiple structures; use --frame N.")

    return atoms


def feature_width(
    n_atoms: int,
    displacement_axes: tuple[int, ...],
    cell_axes: tuple[int, ...],
) -> int:
    return len(cell_axes) + n_atoms * len(displacement_axes)


def scaled_feature_batch(
    raw: np.ndarray,
    n_cell_features: int,
    cell_feature_scale: float,
) -> np.ndarray:
    value = np.asarray(raw, dtype=np.float32).copy()
    if n_cell_features > 0:
        value[:, :n_cell_features] *= float(cell_feature_scale)
    return value


def auto_cluster_grid(n_clusters: int) -> tuple[int, int]:
    if n_clusters <= 100:
        ncols = 10
    elif n_clusters <= 160:
        ncols = 16
    else:
        ncols = int(math.ceil(math.sqrt(n_clusters * 1.4)))
    nrows = int(math.ceil(n_clusters / ncols))
    return nrows, ncols


def compute_labels_chunked(
    features: np.memmap,
    centers: np.ndarray,
    n_cell_features: int,
    cell_feature_scale: float,
    batch_size: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(features)

    labels = np.empty(n, dtype=np.int32)
    min_dists = np.empty(n, dtype=np.float64)

    scaled_centers = np.asarray(centers, dtype=np.float32).copy()
    if n_cell_features > 0:
        scaled_centers[:, :n_cell_features] *= float(cell_feature_scale)

    for begin in range(0, n, batch_size):
        end = min(begin + batch_size, n)
        batch = scaled_feature_batch(
            features[begin:end],
            n_cell_features,
            cell_feature_scale,
        )

        lbl, dist = pairwise_distances_argmin_min(
            batch,
            scaled_centers,
            metric="euclidean",
        )

        labels[begin:end] = lbl.astype(np.int32)
        min_dists[begin:end] = dist.astype(np.float64)

    return labels, min_dists


# ===========================================================
# MAIN FIGURE
# ===========================================================

def make_figure(
    workdir: Path,
    output: Path,
    max_points_for_plot: int | None,
    rasterize_points: bool,
    pca_on_scaled_features: bool,
    assignment_batch: int,
) -> dict:
    #set_publication_style()

    metadata_path = workdir / "sampler_metadata.json"
    feature_path = workdir / "candidate_features.dat"
    selected_indices_path = workdir / "selected_indices.npy"
    distance_path = workdir / "distance_to_centroid.npy"
    centers_path = workdir / "cluster_centers.npy"

    for needed in [
        metadata_path,
        feature_path,
        selected_indices_path,
        distance_path,
        centers_path,
    ]:
        if not needed.exists():
            raise FileNotFoundError(needed)

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    cfg = metadata["config"]
    geom = metadata["resolved_geometry"]

    input_path = Path(cfg["input"]).expanduser().resolve()
    base = load_reference(str(input_path), str(cfg.get("frame", "0")))

    displacement_axes = parse_axes(geom["active_axes"])
    cell_axes = parse_vec_string(geom["active_vec"])

    n_candidates = int(cfg["n_candidates"])
    n_clusters = int(cfg["n_clusters"])
    cell_feature_scale = float(cfg["cell_feature_scale"])
    n_cell_features = len(cell_axes)

    width = feature_width(
        len(base),
        displacement_axes,
        cell_axes,
    )

    features = np.memmap(
        feature_path,
        mode="r",
        dtype="float32",
        shape=(n_candidates, width),
    )

    selected_indices = np.asarray(np.load(selected_indices_path), dtype=np.int64)
    representative_distances = np.asarray(np.load(distance_path), dtype=np.float64)
    centers = np.asarray(np.load(centers_path), dtype=np.float32)

    print("Assigning the 100000 candidates to the saved centroids...")
    labels, candidate_distances = compute_labels_chunked(
        features=features,
        centers=centers,
        n_cell_features=n_cell_features,
        cell_feature_scale=cell_feature_scale,
        batch_size=assignment_batch,
    )

    counts = np.bincount(labels, minlength=n_clusters)

    if pca_on_scaled_features:
        print("Computing PCA on the scaled features (same space as KMeans)...")
        pca_input = scaled_feature_batch(
            features,
            n_cell_features,
            cell_feature_scale,
        )
        centers_for_pca = scaled_feature_batch(
            centers,
            n_cell_features,
            cell_feature_scale,
        )
    else:
        print("Computing PCA on the raw features...")
        pca_input = np.asarray(features)
        centers_for_pca = centers

    pca = PCA(
        n_components=3,
        random_state=int(cfg.get("seed", 42)),
    )

    Xp = pca.fit_transform(pca_input)
    centers_pca = pca.transform(centers_for_pca)
    reps_pca = Xp[selected_indices]

    explained = pca.explained_variance_ratio_ * 100.0
    centroid_distances = pairwise_distances(centers_for_pca)

    if max_points_for_plot is not None and max_points_for_plot < n_candidates:
        rng = np.random.default_rng(int(cfg.get("seed", 42)))
        plot_idx = rng.choice(
            n_candidates,
            size=max_points_for_plot,
            replace=False,
        )
    else:
        plot_idx = np.arange(n_candidates)

    Xp_plot = Xp[plot_idx]
    labels_plot = labels[plot_idx]

    cmap = cluster_colormap(n_clusters)
    norm = mpl.colors.BoundaryNorm(
        boundaries=np.arange(-0.5, n_clusters + 0.5, 1),
        ncolors=n_clusters,
    )

    nrows_grid, ncols_grid = auto_cluster_grid(n_clusters)

    fig_width = 2.0 * column_width
    fig_height = 3.0 * column_width * 0.75

    fig = plt.figure(
        figsize=(fig_width, fig_height),
        constrained_layout=False,
    )

    gs = GridSpec(
        3,
        2,
        figure=fig,
        #height_ratios=[1.08, 1.0, 0.55 + 0.17 * nrows_grid],
        height_ratios=[1.0, 1.0, 1.0],
        width_ratios=[1.0, 1.0],
        hspace=0.32,
        wspace=0.32,
    )

    # =======================================================
    # a
    # =======================================================
    ax_a = fig.add_subplot(gs[0, 0], projection="3d")
    ax_a.set_box_aspect((1, 1, 1))
    ha = ax_a.scatter(
        Xp_plot[:, 0],
        Xp_plot[:, 1],
        Xp_plot[:, 2],
        c=labels_plot,
        cmap=cmap,
        norm=norm,
        s=3,
        alpha=0.55,
        linewidths=0,
        rasterized=rasterize_points,
    )

    ax_a.scatter(
        reps_pca[:, 0],
        reps_pca[:, 1],
        reps_pca[:, 2],
        c="cyan",
        s=24,
        marker="*",
        linewidths=0.4,
        edgecolors="black",
        label="Selected representatives",
        depthshade=False,
    )
    
    ax_a.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax_a.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax_a.zaxis.set_minor_locator(AutoMinorLocator(2))
    
    # --- GRID AND PANE CUSTOMIZATION ---
    # 1. Make the panel backgrounds white/transparent
    ax_a.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax_a.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax_a.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    
    # 2. Make the grid lines lighter and thinner
    ax_a.xaxis._axinfo["grid"].update({'color': '#E5E5E5', 'linewidth': 0.5})
    ax_a.yaxis._axinfo["grid"].update({'color': '#E5E5E5', 'linewidth': 0.5})
    ax_a.zaxis._axinfo["grid"].update({'color': '#E5E5E5', 'linewidth': 0.5})
    # ----------------------------------------

    # ax_a.set_title(
    #     "K-means partition of the phonon-like configurational ensemble",
    #     pad=8,
    #     fontweight="bold",
    # )

    ax_a.view_init(elev=21, azim=-55)
    
    # cbar_a = fig.colorbar(ha, ax=ax_a, fraction=0.046, pad=0.04)
    # cbar_a.set_label("Local density")
    #ax_a.tick_params(labelsize=7, pad=1)
    #ax_a.grid(True, alpha=0.25)
    
    #ax_a.legend(
            #frameon=False,
            #loc="upper right",
            #handletextpad=0.3,
            #borderpad=0.2,
        #)
        
    # Force the numbers (ticks) to recede inward/close to the axis line
    ax_a.xaxis.set_tick_params(pad=-4)
    ax_a.yaxis.set_tick_params(pad=-4)
    ax_a.zaxis.set_tick_params(pad=-4)

    # Force the main labels (PC1, PC2, PC3) to stick to the axes
    # Negative values here push the text inward, close to the numbers
    ax_a.set_xlabel(fr"PC1 ({explained[0]:.1f}%)", labelpad=-8)
    ax_a.set_ylabel(fr"PC2 ({explained[1]:.1f}%)", labelpad=-8)
    ax_a.set_zlabel(fr"PC3 ({explained[2]:.1f}%)", labelpad=-8)
    
    # Shrink the internal view box to give breathing room to the texts at the edges
    # The default is 10. Bringing it to 8.5 shrinks the cube without touching the texts, bringing them closer.
    ax_a.dist = 8.5 


    add_panel_label(ax_a, "a)", x=-0.18, y=1.02)
    
    # =======================================================
    # b
    # =======================================================
    ax_b = fig.add_subplot(gs[0, 1])

    # norm = mpl.colors.BoundaryNorm(
    #         boundaries=np.arange(-0.5, n_clusters + 0.5, 1),
    #         ncolors=n_clusters,
    #     )
    hb = ax_b.hexbin(
        Xp_plot[:, 0],
        Xp_plot[:, 1],
        gridsize=45,
        mincnt=1,
        cmap="magma",
        linewidths=0.0,
        rasterized=rasterize_points,
        norm=LogNorm()
    )

    ax_b.scatter(
        reps_pca[:, 0],
        reps_pca[:, 1],
        c="cyan",
        s=24,
        marker="*",
        linewidths=0.4,
        edgecolors="black",
        label="Selected representatives",
    )
    ax_b.set_xlabel(fr"PC1 ({explained[0]:.1f}%)")
    ax_b.set_ylabel(fr"PC2 ({explained[1]:.1f}%)")

    format_2d_axis(ax_b, xtics_minor=2, ytics_minor=2, major=0)

    cbar_b = fig.colorbar(hb, ax=ax_b, fraction=0.046, pad=0.04)
    cbar_b.set_label("Local density")
    
    # Force scientific notation on the colorbar
    # cbar_b.formatter.set_powerlimits((0, 0)) 
    # cbar_b.formatter.set_useMathText(True)  # Uses the nice LaTeX format (10³) instead of '1e3'
    # cbar_b.update_ticks()

    ax_b.legend(loc="lower center",
                bbox_to_anchor=(0.5, 0.1),
                handlelength=1.0,
                handletextpad=0.3,
                #fontsize=6
                ).get_frame().set_linewidth(0.5)

    add_panel_label(ax_b, "b)")
    
    # =======================================================
    # c
    # =======================================================
    ax_c = fig.add_subplot(gs[1, 0])

    #xclusters = np.arange(n_clusters)
    xclusters = np.arange(1, n_clusters + 1)
    mean_count = np.mean(counts)
    std_count = np.std(counts)

    ax_c.bar(
        xclusters,
        counts,
        width=0.85,
        color="#ff6b6b",
        edgecolor="none",
        zorder=1
    )

    ax_c.axhline(
        mean_count,
        color="black",
        lw=1.0,
        ls="--",
        label=f"Mean = {mean_count:.0f}",
    )

    ax_c.fill_between(
        xclusters,
        mean_count - std_count,
        mean_count + std_count,
        color="gray",
        alpha=0.10,
        linewidth=0,
        label=f"±1 s.d. = {std_count:.0f}",
        zorder=0
    )

    # ax_c.set_title(
    #     f"Population of the {n_clusters} clusters",
    #     fontweight="bold",
    # )
    ax_c.set_xlabel("Cluster index")
    ax_c.set_ylabel("Configurations")

    ax_c.set_xlim(-1, n_clusters)
    ax_c.set_ylim(0, max(counts) * 1.2 if len(counts) else 1)

    #ax_c.spines["top"].set_visible(False)
    #ax_c.spines["right"].set_visible(False)

    ax_c.legend(loc="upper center",
                bbox_to_anchor=(0.5, 0.98),
                handlelength=1.0,
                handletextpad=0.3,
                #fontsize=6
                ncol=2
                ).get_frame().set_linewidth(0.5)

    format_2d_axis(ax_c, xtics_minor=4, ytics_minor=2, major=0)
    add_panel_label(ax_c, "c)")

    # =======================================================
    # d
    # =======================================================
    ax_d = fig.add_subplot(gs[1, 1])

    sorted_dist = np.sort(representative_distances[np.isfinite(representative_distances)])
    cumulative = np.arange(1, len(sorted_dist) + 1) / max(len(sorted_dist), 1)

    ax_d.plot(
        sorted_dist,
        cumulative,
        color="gray",
        #lw=2.0,
    )

    ax_d.scatter(
        sorted_dist,
        cumulative,
        s=18,
        color="magenta",
        edgecolor="white",
        linewidth=0.35,
        zorder=3,
    )

    # ax_d.set_title(
    #     "Representatives are close to their cluster centroids",
    #     fontweight="bold",
    # )
    ax_d.set_xlabel("Distance to assigned centroid (Å)")
    ax_d.set_ylabel("Cumulative fraction")
    ax_d.set_ylim(-0.1, 1.1)

    #ax_d.spines["top"].set_visible(False)
    #ax_d.spines["right"].set_visible(False)
    
    format_2d_axis(ax_d, xtics_minor=5, ytics_minor=2, major=2)

    add_panel_label(ax_d, "d)")
    fig.align_xlabels([ax_d, ax_c])

    # =======================================================
    # g
    # =======================================================
    nrows_grid = 10
    ncols_grid = 20
    outer = gs[2, :]
    gs_inner = GridSpecFromSubplotSpec(
        nrows_grid,
        ncols_grid,
        subplot_spec=outer,
        wspace=0.05,
        hspace=0.05,
    )

    xmin, xmax = np.percentile(Xp[:, 0], [0.5, 99.5])
    ymin, ymax = np.percentile(Xp[:, 1], [0.5, 99.5])

    for k in range(nrows_grid * ncols_grid):
        ax = fig.add_subplot(gs_inner[k // ncols_grid, k % ncols_grid])

        if k >= n_clusters:
            ax.set_axis_off()
            continue

        idx_k = np.where(labels == k)[0]

        ax.scatter(
            Xp_plot[:, 0],
            Xp_plot[:, 1],
            color="lightgray",
            s=0.25,
            alpha=0.12,
            linewidths=0,
            rasterized=rasterize_points,
        )

        ax.scatter(
            Xp[idx_k, 0],
            Xp[idx_k, 1],
            color=cmap(k / max(n_clusters - 1, 1)),
            s=1.6,
            alpha=0.85,
            linewidths=0,
            rasterized=rasterize_points,
        )

        # 1. Get the original coordinates
        x_atual = reps_pca[k, 0]
        y_atual = reps_pca[k, 1]

        # 2. Check whether they are valid numbers (avoids NaN and Infinity)
        num_valido = np.isfinite(x_atual) and np.isfinite(y_atual)

        # 3. Check whether they are within the visible limits of the miniplot
        dentro_dos_limites = False
        if num_valido:
            dentro_dos_limites = (xmin <= x_atual <= xmax) and (ymin <= y_atual <= ymax)

        # 4. Final condition: if the cluster is empty, or invalid, or outside the plot
        if len(idx_k) == 0 or not num_valido or not dentro_dos_limites:
            # Force the star to the exact center of the miniplot
            star_x = (xmin + xmax) / 2
            star_y = (ymin + ymax) / 2
            star_color = "cyan"  # Red star indicates it was artificially corrected
        else:
            # Original position is correct and visible
            star_x = x_atual
            star_y = y_atual
            star_color = "cyan" # Its default color from the previous images

        # 5. Plot the star, ensuring it stays on top (large zorder)
        ax.scatter(
            star_x,
            star_y,
            c=star_color,
            s=12,
            marker="*",
            edgecolor="black",
            linewidths=0.4,
            zorder=10,  # Increased to guarantee maximum rendering priority
        )


        # ax.scatter(
        #     reps_pca[k, 0],
        #     reps_pca[k, 1],
        #     c="magenta",
        #     edgecolors="white",
        #     s=8,
        #     marker="*",
        #     linewidths=0.2,
        # )

        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)

        ax.set_xticks([])
        ax.set_yticks([])

        for spine in ax.spines.values():
            spine.set_linewidth(0.25)
            spine.set_color("black")

        ax.text(
            0.04,
            0.90,
            str(k+1),
            transform=ax.transAxes,
            fontsize=3,
            #fontweight="bold",
            ha="left",
            va="top",
        )

    ax_g_label = fig.add_subplot(outer)
    ax_g_label.set_axis_off()

    ax_g_label.text(
        -0.02,
        1.1,
        "e)",
        transform=ax_g_label.transAxes,
        va="top",
        ha="left",
    )

    # ax_g_label.text(
    #     0.5,
    #     1.025,
    #     f"Individual PCA projections of the {n_clusters} clusters",
    #     transform=ax_g_label.transAxes,
    #     fontsize=11,
    #     fontweight="bold",
    #     ha="center",
    #     va="top",
    # )

    # ax_g_label.text(
    #     0.5,
    #     -0.055,
    #     "Each mini-panel highlights one cluster in color over the full "
    #     "phonon-like ensemble in gray; black stars indicate the selected "
    #     "representative configurations.",
    #     transform=ax_g_label.transAxes,
    #     fontsize=8,
    #     ha="center",
    #     va="top",
    # )

    # =======================================================
    # GLOBAL TITLE
    # =======================================================
    # fig.suptitle(
    #     "Post-processing of the corrected phonon-like + MiniBatchKMeans workflow",
    #     y=0.985,
    #     fontweight="bold",
    # )

    # metadata_text = (
    #     f"Reference: {input_path.name} | "
    #     f"Atoms: {len(base)} | "
    #     f"Candidates: {n_candidates:,} | "
    #     f"Clusters: {n_clusters} | "
    #     f"Selected structures: {len(selected_indices)}"
    # )

    # fig.text(
    #     0.5,
    #     0.955,
    #     metadata_text,
    #     ha="center",
    #     va="center",
    #     fontsize=9,
    #     fontweight="bold",
    # )

    print(f"Saving figure to: {output}")
    #plt.tight_layout()
    fig.savefig(
        output, dpi=300, bbox_inches="tight", pad_inches=0.1, facecolor="w"
    )

    plt.close(fig)

    return {
        "labels": labels,
        "cluster_counts": counts,
        "representative_indices": selected_indices,
        "representative_distances": representative_distances,
        "candidate_distances": candidate_distances,
        "pca_explained_variance_percent": explained,
        "centroid_distances": centroid_distances,
    }


# ===========================================================
# CLI
# ===========================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generates a post-processing SVG figure for the phonon-like + MiniBatchKMeans workflow."
    )

    parser.add_argument(
        "--workdir",
        default=".",
        help="Directory with candidate_features.dat, *.npy and sampler_metadata.json",
    )

    parser.add_argument(
        "--output",
        default="analysis.png",
        help="Output file",
    )

    parser.add_argument(
        "--max-points-for-plot",
        type=int,
        default=30000,
        help="Subsampling for visualization only. Use 0 to plot all points.",
    )

    parser.add_argument(
        "--no-rasterize",
        action="store_true",
        help="Do not rasterize dense point clouds in the SVG",
    )

    parser.add_argument(
        "--pca-on-raw-features",
        action="store_true",
        help="Uses PCA on raw features; default uses the scaled features from KMeans",
    )

    parser.add_argument(
        "--assignment-batch",
        type=int,
        default=4096,
        help="Batch size for assigning candidates to centroids",
    )

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    max_points = None if int(args.max_points_for_plot) <= 0 else int(args.max_points_for_plot)

    results = make_figure(
        workdir=Path(args.workdir).expanduser().resolve(),
        output=Path(args.output).expanduser().resolve(),
        max_points_for_plot=max_points,
        rasterize_points=not args.no_rasterize,
        pca_on_scaled_features=not args.pca_on_raw_features,
        assignment_batch=int(args.assignment_batch),
    )

    print("\nSummary:")
    print(f"  Clusters                      : {len(results['cluster_counts'])}")
    print(f"  Mean per cluster              : {np.mean(results['cluster_counts']):.3f}")
    print(f"  Std per cluster               : {np.std(results['cluster_counts']):.3f}")
    print(f"  Smallest cluster              : {np.min(results['cluster_counts'])}")
    print(f"  Largest cluster               : {np.max(results['cluster_counts'])}")
    print(f"  Mean distance to centroid     : {np.mean(results['representative_distances']):.6f}")
    print(f"  Maximum distance              : {np.max(results['representative_distances']):.6f}")
    print(
        "  Explained PCA (%)             : "
        + ", ".join(f"PC{i+1}={v:.3f}" for i, v in enumerate(results["pca_explained_variance_percent"]))
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())