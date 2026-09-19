#!/usr/bin/env python3
"""
plot_kmeans_diagnostics.py

Diagnostic plots for the outputs of phonon_kmeans_sampler_v2.py.

Reads, from --workdir:
    candidate_features.dat   (float32 memmap, shape [n_candidates, F])
    cluster_centers.npy      (float32, shape [n_clusters, F], SCALED
                               feature space -- the one MiniBatchKMeans
                               was fit on)
    distance_to_centroid.npy (float64, shape [n_clusters]; distance of
                               the SAVED representative to its centroid)
    selected_indices.npy     (int64, shape [n_clusters]; row of
                               candidate_features.dat kept per cluster)
    sampler_metadata.json    (config + resolved geometry written by the
                               sampler)

candidate_features.dat only stores raw (unscaled) features, so this
script recomputes the exact same scaling the sampler used
(scaled_feature_batch: cell part multiplied by --cell-feature-scale)
before doing anything that must live in the same space as
cluster_centers.npy (PCA, per-candidate cluster assignment, centroid
separation).

Because per-candidate cluster labels are not stored by the sampler, this
script recomputes them by nearest-centroid assignment against
cluster_centers.npy -- mathematically identical to what
MiniBatchKMeans.predict() would return, since the centers are already
converged.

Produces one composite figure (a-g), styled after the reference report
figure:
    a) 3D PCA of the full candidate ensemble, colored by cluster
    b) 2D PCA of the full ensemble with representative structures marked
    c) Population (number of assigned candidates) per cluster
    d) Cumulative distribution of representative-to-centroid distance
    e) Pairwise distance matrix between cluster centroids
    f) 2D density (hexbin) of the ensemble with representatives marked
    g) Small-multiples grid: one PCA panel per cluster

Dependencies
------------
    pip install numpy matplotlib
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (registers 3D proj.)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Plots diagnostic panels (PCA, cluster population, centroid "
            "separation, density) from phonon_kmeans_sampler_v2.py outputs."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example:
  python plot_kmeans_diagnostics.py \\
      --workdir phonon_kmeans_work \\
      --output-dir phonon_kmeans_plots
""",
    )

    parser.add_argument(
        "--workdir",
        default="phonon_kmeans_work",
        help=(
            "Directory containing candidate_features.dat, "
            "cluster_centers.npy, distance_to_centroid.npy, "
            "selected_indices.npy and sampler_metadata.json. "
            "Default: phonon_kmeans_work"
        ),
    )

    parser.add_argument(
        "--output-dir",
        default="phonon_kmeans_plots",
        help="Directory where figures are written. Default: phonon_kmeans_plots",
    )

    parser.add_argument(
        "--max-scatter-points",
        type=int,
        default=20_000,
        help=(
            "Maximum number of background candidates drawn in the "
            "scatter/hexbin panels (subsampled if exceeded). "
            "Default: 20000"
        ),
    )

    parser.add_argument(
        "--assignment-batch",
        type=int,
        default=4_000,
        help=(
            "Batch size used when assigning candidates to their nearest "
            "cluster centroid. Default: 4000"
        ),
    )

    parser.add_argument(
        "--grid-cols",
        type=int,
        default=10,
        help="Number of columns in the per-cluster small-multiples grid (panel g). Default: 10",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed used only for subsampling background points. Default: 0",
    )

    parser.add_argument(
        "--dpi",
        type=int,
        default=150,
        help="Figure resolution. Default: 150",
    )

    parser.add_argument(
        "--format",
        choices=("png", "pdf", "svg"),
        default="png",
        help="Output image format. Default: png",
    )

    parser.add_argument(
        "--file-name",
        default="kmeans_diagnostics",
        help="Base file name (without extension) for the composite figure.",
    )

    return parser


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

def load_metadata(workdir: Path) -> dict[str, Any]:
    path = workdir / "sampler_metadata.json"
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def n_cell_features_from_metadata(metadata: dict[str, Any]) -> int:
    """Number of active lattice-vector components in the packed feature."""
    active_vec = metadata["resolved_geometry"]["active_vec"]
    if active_vec == "none":
        return 0
    return len(active_vec.split())


def infer_feature_width(
    feature_path: Path,
    n_candidates: int,
) -> int:
    """
    candidate_features.dat has no header; its shape is only implied by
    n_candidates (from the metadata) and the on-disk byte size
    (float32 = 4 bytes/value).
    """
    size_bytes = os.path.getsize(feature_path)
    n_values = size_bytes // 4

    if n_values % n_candidates != 0:
        raise ValueError(
            f"candidate_features.dat size ({size_bytes} bytes) is not "
            f"consistent with n_candidates={n_candidates} at float32."
        )

    return n_values // n_candidates


def load_arrays(
    workdir: Path,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    cfg = metadata["config"]
    n_candidates = int(cfg["n_candidates"])

    feature_path = workdir / "candidate_features.dat"
    feature_width = infer_feature_width(feature_path, n_candidates)

    features = np.memmap(
        feature_path,
        mode="r",
        dtype="float32",
        shape=(n_candidates, feature_width),
    )

    centers = np.load(workdir / "cluster_centers.npy")
    distance_to_centroid = np.load(workdir / "distance_to_centroid.npy")
    selected_indices = np.load(workdir / "selected_indices.npy")

    if centers.shape[1] != feature_width:
        raise ValueError(
            f"cluster_centers.npy width ({centers.shape[1]}) does not "
            f"match candidate_features.dat width ({feature_width})."
        )

    return {
        "features": features,
        "centers": centers,
        "distance_to_centroid": distance_to_centroid,
        "selected_indices": selected_indices,
        "n_candidates": n_candidates,
        "n_clusters": centers.shape[0],
        "feature_width": feature_width,
        "n_cell_features": n_cell_features_from_metadata(metadata),
        "cell_feature_scale": float(cfg["cell_feature_scale"]),
    }


# --------------------------------------------------------------------------
# Feature-space helpers (mirror the sampler's own scaling exactly)
# --------------------------------------------------------------------------

def scaled_feature_batch(
    raw: np.ndarray,
    n_cell_features: int,
    cell_feature_scale: float,
) -> np.ndarray:
    """Identical to the sampler's own scaled_feature_batch()."""
    value = np.asarray(raw, dtype=np.float32).copy()
    if n_cell_features > 0:
        value[:, :n_cell_features] *= float(cell_feature_scale)
    return value


def assign_nearest_centroid(
    features: np.memmap,
    centers: np.ndarray,
    n_cell_features: int,
    cell_feature_scale: float,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Recomputes, for every candidate, which centroid it is closest to and
    how far away it is -- equivalent to MiniBatchKMeans.predict() on the
    already-converged centers, but without needing scikit-learn or the
    original model object.
    """
    n_candidates = features.shape[0]
    labels = np.empty(n_candidates, dtype=np.int64)
    distances = np.empty(n_candidates, dtype=np.float64)

    centers_sq = np.sum(centers.astype(np.float64) ** 2, axis=1)

    for begin in range(0, n_candidates, batch_size):
        end = min(begin + batch_size, n_candidates)

        batch = scaled_feature_batch(
            raw=np.asarray(features[begin:end]),
            n_cell_features=n_cell_features,
            cell_feature_scale=cell_feature_scale,
        ).astype(np.float64)

        # ||x - c||^2 = ||x||^2 - 2 x.c + ||c||^2
        cross = batch @ centers.astype(np.float64).T
        batch_sq = np.sum(batch ** 2, axis=1, keepdims=True)
        sq_dist = batch_sq - 2.0 * cross + centers_sq[None, :]
        sq_dist = np.clip(sq_dist, 0.0, None)

        local_labels = np.argmin(sq_dist, axis=1)
        local_distances = np.sqrt(
            sq_dist[np.arange(end - begin), local_labels]
        )

        labels[begin:end] = local_labels
        distances[begin:end] = local_distances

    return labels, distances


# --------------------------------------------------------------------------
# PCA (plain numpy SVD, no extra dependency)
# --------------------------------------------------------------------------

def fit_pca(
    x: np.ndarray,
    n_components: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns (mean, components, explained_variance_ratio).
    components has shape [n_components, n_features]; project new data
    with (x - mean) @ components.T
    """
    mean = x.mean(axis=0)
    centered = x - mean

    # Economy SVD: centered = U S Vt
    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)

    total_variance = np.sum(singular_values ** 2)
    explained = (singular_values ** 2) / total_variance

    return (
        mean,
        vt[:n_components],
        explained[:n_components],
    )


def pca_transform(
    x: np.ndarray,
    mean: np.ndarray,
    components: np.ndarray,
) -> np.ndarray:
    return (x - mean) @ components.T


# --------------------------------------------------------------------------
# Panels
# --------------------------------------------------------------------------

def subsample_indices(
    n_total: int,
    max_points: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if n_total <= max_points:
        return np.arange(n_total)
    return rng.choice(n_total, size=max_points, replace=False)


def panel_a_pca3d(
    ax,
    proj3: np.ndarray,
    labels: np.ndarray,
    explained: np.ndarray,
) -> None:
    ax.scatter(
        proj3[:, 0],
        proj3[:, 1],
        proj3[:, 2],
        c=labels,
        cmap="turbo",
        s=4,
        alpha=0.5,
        linewidths=0,
    )
    ax.set_xlabel(f"PC1 ({explained[0] * 100:.1f}%)")
    ax.set_ylabel(f"PC2 ({explained[1] * 100:.1f}%)")
    ax.set_zlabel(f"PC3 ({explained[2] * 100:.1f}%)")
    ax.set_title("a) K-means partition of the configurational ensemble")


def panel_b_pca2d_representatives(
    ax,
    proj_bg: np.ndarray,
    labels_bg: np.ndarray,
    proj_reps: np.ndarray,
    explained: np.ndarray,
) -> None:
    ax.scatter(
        proj_bg[:, 0],
        proj_bg[:, 1],
        c=labels_bg,
        cmap="turbo",
        s=3,
        alpha=0.35,
        linewidths=0,
    )
    ax.scatter(
        proj_reps[:, 0],
        proj_reps[:, 1],
        facecolors="white",
        edgecolors="black",
        marker="o",
        s=18,
        linewidths=0.6,
        label="Representative structures",
    )
    ax.set_xlabel(f"PC1 ({explained[0] * 100:.1f}%)")
    ax.set_ylabel(f"PC2 ({explained[1] * 100:.1f}%)")
    ax.set_title("b) Representative configurations sampled from all clusters")
    ax.legend(loc="upper right", fontsize=7, frameon=False)


def panel_c_population(ax, labels_bg: np.ndarray, n_clusters: int) -> None:
    counts = np.bincount(labels_bg, minlength=n_clusters)
    ax.bar(np.arange(n_clusters), counts, width=0.9, color="#3b7bbf")
    ax.axhline(
        counts.mean(),
        color="gray",
        linestyle="--",
        linewidth=1,
    )
    ax.set_xlabel("Cluster index")
    ax.set_ylabel("Number of configurations")
    ax.set_title("c) Uniform population of the clusters")


def panel_d_distance_cdf(ax, distance_to_centroid: np.ndarray) -> None:
    sorted_distance = np.sort(distance_to_centroid)
    cumulative = np.arange(1, len(sorted_distance) + 1) / len(sorted_distance)
    ax.plot(sorted_distance, cumulative, marker="o", markersize=3, linewidth=1)
    ax.set_xlabel("Distance to assigned centroid")
    ax.set_ylabel("Cumulative fraction")
    ax.set_title("d) Representatives are close to their cluster centroids")


def panel_e_centroid_separation(ax, centers: np.ndarray) -> None:
    diff = centers[:, None, :] - centers[None, :, :]
    dist = np.sqrt(np.sum(diff.astype(np.float64) ** 2, axis=-1))
    image = ax.imshow(dist, cmap="viridis", origin="lower")
    ax.set_xlabel("Cluster index")
    ax.set_ylabel("Cluster index")
    ax.set_title("e) Separation among cluster centroids")
    plt.colorbar(image, ax=ax, label="Centroid distance", fraction=0.046, pad=0.04)


def panel_f_density(
    ax,
    proj_bg: np.ndarray,
    proj_reps: np.ndarray,
    explained: np.ndarray,
) -> None:
    hb = ax.hexbin(
        proj_bg[:, 0],
        proj_bg[:, 1],
        gridsize=60,
        cmap="magma",
        mincnt=1,
    )
    ax.scatter(
        proj_reps[:, 0],
        proj_reps[:, 1],
        marker="*",
        s=40,
        facecolors="#00e5ff",
        edgecolors="black",
        linewidths=0.4,
        label="Selected representatives",
    )
    ax.set_xlabel(f"PC1 ({explained[0] * 100:.1f}%)")
    ax.set_ylabel(f"PC2 ({explained[1] * 100:.1f}%)")
    ax.set_title("f) Configurational density and selected representatives")
    ax.legend(loc="upper right", fontsize=7, frameon=False)
    plt.colorbar(hb, ax=ax, label="Local density", fraction=0.046, pad=0.04)


def panel_g_per_cluster_grid(
    fig,
    outer_spec,
    proj_bg: np.ndarray,
    labels_bg: np.ndarray,
    proj_reps: np.ndarray,
    n_clusters: int,
    grid_cols: int,
) -> None:
    grid_rows = math.ceil(n_clusters / grid_cols)

    inner = GridSpecFromSubplotSpec(
        grid_rows,
        grid_cols,
        subplot_spec=outer_spec,
        wspace=0.05,
        hspace=0.3,
    )

    xlim = (proj_bg[:, 0].min(), proj_bg[:, 0].max())
    ylim = (proj_bg[:, 1].min(), proj_bg[:, 1].max())

    cmap = plt.get_cmap("turbo")

    for cluster_index in range(n_clusters):
        row, col = divmod(cluster_index, grid_cols)
        ax = fig.add_subplot(inner[row, col])

        ax.scatter(
            proj_bg[:, 0],
            proj_bg[:, 1],
            s=1,
            color="lightgray",
            alpha=0.4,
            linewidths=0,
        )

        mask = labels_bg == cluster_index
        ax.scatter(
            proj_bg[mask, 0],
            proj_bg[mask, 1],
            s=2,
            color=cmap(cluster_index / max(n_clusters - 1, 1)),
            linewidths=0,
        )

        ax.scatter(
            proj_reps[cluster_index, 0],
            proj_reps[cluster_index, 1],
            marker="*",
            s=25,
            color="black",
        )

        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(str(cluster_index), fontsize=6, pad=1)

    fig.text(
        0.5,
        outer_spec.get_position(fig).y1 + 0.005,
        "g) Individual PCA projections of the clusters",
        ha="center",
        fontsize=11,
        fontweight="bold",
    )


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    workdir = Path(args.workdir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = load_metadata(workdir)
    data = load_arrays(workdir, metadata)

    features = data["features"]
    centers = data["centers"]
    distance_to_centroid = data["distance_to_centroid"]
    selected_indices = data["selected_indices"]
    n_clusters = data["n_clusters"]
    n_cell_features = data["n_cell_features"]
    cell_feature_scale = data["cell_feature_scale"]

    rng = np.random.default_rng(args.seed)

    print(f"Candidates       : {data['n_candidates']}")
    print(f"Clusters         : {n_clusters}")
    print(f"Feature width    : {data['feature_width']}")

    print("Assigning every candidate to its nearest centroid...")
    labels_all, distance_all = assign_nearest_centroid(
        features=features,
        centers=centers,
        n_cell_features=n_cell_features,
        cell_feature_scale=cell_feature_scale,
        batch_size=args.assignment_batch,
    )

    bg_indices = subsample_indices(
        n_total=data["n_candidates"],
        max_points=args.max_scatter_points,
        rng=rng,
    )
    bg_indices.sort()

    print(f"Background points for scatter panels: {len(bg_indices)}")

    # MiniBatchKMeans can, in principle, leave a cluster with no assigned
    # candidate; the sampler then stores -1 / inf for that cluster's
    # index/distance. Drop those before indexing candidate_features.dat.
    valid_rep_mask = (selected_indices >= 0) & np.isfinite(
        distance_to_centroid
    )
    n_missing = int((~valid_rep_mask).sum())
    if n_missing:
        print(
            f"WARNING: {n_missing} cluster(s) had no assigned "
            "representative and are skipped in panels b/d/f.",
            file=sys.stderr,
        )
    valid_selected_indices = selected_indices[valid_rep_mask]
    valid_distance_to_centroid = distance_to_centroid[valid_rep_mask]

    scaled_bg = scaled_feature_batch(
        raw=np.asarray(features[bg_indices]),
        n_cell_features=n_cell_features,
        cell_feature_scale=cell_feature_scale,
    ).astype(np.float64)

    scaled_reps = scaled_feature_batch(
        raw=np.asarray(features[valid_selected_indices]),
        n_cell_features=n_cell_features,
        cell_feature_scale=cell_feature_scale,
    ).astype(np.float64)

    print("Fitting PCA on the background sample...")
    mean, components, explained = fit_pca(scaled_bg, n_components=3)

    proj_bg = pca_transform(scaled_bg, mean, components)
    proj_reps = pca_transform(scaled_reps, mean, components)
    proj_centers = pca_transform(
        centers.astype(np.float64), mean, components
    )

    labels_bg = labels_all[bg_indices]

    fig = plt.figure(figsize=(20, 24))
    outer = GridSpec(
        3,
        3,
        figure=fig,
        height_ratios=[1.1, 1.0, 1.6],
        hspace=0.35,
        wspace=0.3,
    )

    ax_a = fig.add_subplot(outer[0, 0], projection="3d")
    panel_a_pca3d(ax_a, proj_bg[:, :3], labels_bg, explained)

    ax_b = fig.add_subplot(outer[0, 1])
    panel_b_pca2d_representatives(
        ax_b, proj_bg[:, :2], labels_bg, proj_reps[:, :2], explained
    )

    ax_c = fig.add_subplot(outer[0, 2])
    panel_c_population(ax_c, labels_bg, n_clusters)

    ax_d = fig.add_subplot(outer[1, 0])
    panel_d_distance_cdf(ax_d, valid_distance_to_centroid)

    ax_e = fig.add_subplot(outer[1, 1])
    panel_e_centroid_separation(ax_e, centers)

    ax_f = fig.add_subplot(outer[1, 2])
    panel_f_density(ax_f, proj_bg[:, :2], proj_reps[:, :2], explained)

    panel_g_per_cluster_grid(
        fig=fig,
        outer_spec=outer[2, :],
        proj_bg=proj_bg[:, :2],
        labels_bg=labels_bg,
        proj_reps=proj_centers[:, :2],
        n_clusters=n_clusters,
        grid_cols=args.grid_cols,
    )

    out_path = output_dir / f"{args.file_name}.{args.format}"
    fig.savefig(out_path, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved figure: {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
