#!/usr/bin/env python3
"""
phonon_kmeans_sampler_v2.py

Generation of "phonon-like" configurations + selection by MiniBatchKMeans.

Main semantics
--------------
--active-axes controls ONLY the Cartesian components of ATOMIC displacements:

    xyz -> displacements in x, y, z; isotropic polarizations on a sphere
    xy  -> displacements in x, y; isotropic polarizations on a circle
    xz  -> displacements in x, z
    x   -> displacements only in x
    etc.

--active-vec controls ONLY which LATTICE VECTORS may change length:

    vx vy vz -> varies cell[0], cell[1], cell[2]
    vx vy    -> varies cell[0], cell[1]
    vz       -> varies cell[2]
    none     -> does not alter the cell
    auto     -> inferred from periodicity/vacuum

Here:
    vx = vector a = cell[0]
    vy = vector b = cell[1]
    vz = vector c = cell[2]

In a usual orthogonal cell this coincides with x/y/z. In an oblique cell,
vx/vy/vz represent vectors a/b/c, not pure Cartesian projections.

Example graphene / any 2D system with vacuum along z
------------------------------------------------------
Atoms may move in x, y, z, including flexural modes out of plane,
but the vacuum vector c remains fixed:

    python phonon_kmeans_sampler_v2.py graphene.cif \
        --active-axes xyz \
        --active-vec vx vy \
        --n-candidates 100000 \
        --n-clusters 100 \
        --max-displacement 0.25 \
        --output selected.extxyz

Cell rule
---------
The same signed rule from the base pipeline is used:

    signed-mean:
        Delta L_alpha = sum_i u_i,alpha / N

    signed-sum:
        Delta L_alpha = sum_i u_i,alpha

The default is signed-mean so the change in cell does not grow artificially
with the number of atoms in the supercell.

To accept ANY combination of --active-axes and --active-vec, the latent
phonon realization is created in the union subspace of the two sets. Then:

    - the part applied to positions is projected onto --active-axes;
    - the part used for Delta L is projected onto --active-vec.

Examples:
    --active-axes xyz --active-vec vx vy
    --active-axes xy  --active-vec vx vy vz
    --active-axes yz  --active-vec vx
    --active-axes xz  --active-vec none

Selection
---------
By default:
    100000 candidates
    100 clusters

MiniBatchKMeans is applied to the feature:

    [Delta L on active-vec] + [displacements on active-axes]

For each cluster, the real candidate closest to the centroid is saved.

Output
------
ASE extended XYZ (extxyz), including generation metadata in atoms.info.

Methodological notes from reviewers incorporated
--------------------------------------------------
- Reviewer 1: the cell may also be perturbed, instead of perturbing only
  atomic coordinates, enabling sampling of relevant lattice strains for
  elastic response / Cij.

- Reviewers 2/3: KMeans does not use absolute Cartesian positions; it uses
  displacements relative to a fixed reference, with fixed atomic indexing,
  and removes translational drift for N > 1. Even so, this representation is
  not generally invariant to rotations or permutations.

Physical note
------------
The modes are "phonon-like": random superpositions of harmonic waves.
They are not eigenfunctions of a dynamic matrix computed by DFT.

Dependencies
------------
    pip install ase numpy scikit-learn
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

try:
    from ase import Atoms
    from ase.io import read, write
except ImportError as exc:
    raise SystemExit(
        "ASE is not installed. Install it with: pip install ase"
    ) from exc


AXIS_TO_INDEX = {"x": 0, "y": 1, "z": 2}
INDEX_TO_AXIS = {0: "x", 1: "y", 2: "z"}

VEC_TO_INDEX = {"vx": 0, "vy": 1, "vz": 2}
INDEX_TO_VEC = {0: "vx", 1: "vy", 2: "vz"}


@dataclass
class SamplerConfig:
    input: str
    output: str = "selected.extxyz"
    workdir: str = "phonon_kmeans_work"

    n_candidates: int = 100_000
    n_clusters: int = 100

    max_displacement: float = 0.25
    amplitude_sampling: str = "fixed"  # fixed | max
    min_modes: int = 3
    max_modes: int = 12
    qmax: int = 4

    seed: int = 42
    kmeans_batch: int = 2048
    cell_feature_scale: float = 10.0

    # Independent.
    active_axes: str = "auto"
    active_vec: tuple[str, ...] = ("auto",)

    # Only inference/metadata. It does not limit active_axes/active_vec.
    dimension: str = "auto"  # auto | 0 | 1 | 2 | 3

    cell_delta_rule: str = "signed-mean"

    frame: str = "0"
    keep_features: bool = False


@dataclass(frozen=True)
class GeometryMode:
    dimension: int
    displacement_axes: tuple[int, ...]
    cell_axes: tuple[int, ...]
    inferred_periodic_axes: tuple[int, ...]
    source: str

    @property
    def axis_string(self) -> str:
        return "".join(
            INDEX_TO_AXIS[i] for i in self.displacement_axes
        )

    @property
    def cell_vec_string(self) -> str:
        if not self.cell_axes:
            return "none"
        return " ".join(
            INDEX_TO_VEC[i] for i in self.cell_axes
        )

    @property
    def periodic_axis_string(self) -> str:
        if not self.inferred_periodic_axes:
            return "none"
        return "".join(
            INDEX_TO_AXIS[i] for i in self.inferred_periodic_axes
        )


def parse_axes(text: str) -> tuple[int, ...]:
    """Parses any combination of x/y/z."""
    value = (
        text.strip()
        .lower()
        .replace(",", "")
        .replace(" ", "")
    )

    if value == "auto":
        raise ValueError("'auto' must be resolved separately.")
    if not value:
        raise ValueError("Empty axis list.")

    invalid = sorted(set(value) - set("xyz"))
    if invalid:
        raise ValueError(
            f"Invalid axes: {invalid}. Use only x, y, z."
        )

    if len(value) != len(set(value)):
        raise ValueError(f"Repeated axes in {text!r}.")

    return tuple(
        AXIS_TO_INDEX[ch] for ch in "xyz" if ch in value
    )


def parse_active_vec(
    values: Sequence[str] | str,
) -> tuple[int, ...] | str:
    """
    Accepts:
        --active-vec vx vy vz
        --active-vec vx vy
        --active-vec vx,vy
        --active-vec auto
        --active-vec none
    """
    if isinstance(values, str):
        raw_values = [values]
    else:
        raw_values = list(values)

    tokens: list[str] = []
    for raw in raw_values:
        tokens.extend(
            raw.lower().replace(",", " ").split()
        )

    if not tokens:
        raise ValueError("--active-vec cannot be empty.")

    if "auto" in tokens:
        if len(tokens) != 1:
            raise ValueError(
                "'auto' cannot be combined with vx/vy/vz/none."
            )
        return "auto"

    if "none" in tokens:
        if len(tokens) != 1:
            raise ValueError(
                "'none' cannot be combined with vx/vy/vz/auto."
            )
        return "none"

    invalid = [
        token for token in tokens if token not in VEC_TO_INDEX
    ]
    if invalid:
        raise ValueError(
            f"Invalid vectors in --active-vec: {invalid}. "
            "Use vx, vy, vz, auto or none."
        )

    if len(tokens) != len(set(tokens)):
        raise ValueError(
            f"Repeated vectors in --active-vec: {tokens}"
        )

    selected = set(tokens)
    return tuple(
        VEC_TO_INDEX[token]
        for token in ("vx", "vy", "vz")
        if token in selected
    )


def _auto_periodic_geometry(
    atoms: Atoms,
) -> tuple[int, tuple[int, ...], str]:
    """
    Conservative inference of periodicity/dimensionality.

    1. Respects explicit pbc when there are 0, 1 or 2 axes.
    2. If pbc=True in xyz, it attempts to recognize clear vacuum.
    3. If ambiguous -> 3D.
    """
    pbc = np.asarray(atoms.pbc, dtype=bool)
    n_pbc = int(pbc.sum())

    if n_pbc == 0:
        return 0, (), "ASE pbc=False -> 0D/molecular"

    if n_pbc in (1, 2):
        axes = tuple(
            int(i) for i in np.where(pbc)[0]
        )
        return n_pbc, axes, "ASE pbc"

    lengths = np.asarray(
        atoms.cell.lengths(), dtype=np.float64
    )

    if np.any(lengths <= 1.0e-12):
        return (
            3,
            (0, 1, 2),
            "full pbc with degenerate cell; treated as 3D",
        )

    order = np.argsort(lengths)
    sorted_lengths = lengths[order]

    # 1D: two vectors are much longer than the smallest.
    short_axis = int(order[0])
    if (
        sorted_lengths[1] >= 10.0
        and sorted_lengths[2] >= 10.0
        and sorted_lengths[1] > 1.8 * sorted_lengths[0]
        and sorted_lengths[2] > 1.8 * sorted_lengths[0]
    ):
        return (
            1,
            (short_axis,),
            "heuristic for two vacuum axes",
        )

    # 2D: one vector is clearly longer.
    long_axis = int(order[2])
    plane_axes = tuple(
        i for i in range(3) if i != long_axis
    )
    if (
        lengths[long_axis] >= 10.0
        and lengths[long_axis]
        > 1.5 * max(lengths[list(plane_axes)])
    ):
        return (
            2,
            plane_axes,
            "heuristic for one vacuum axis",
        )

    return (
        3,
        (0, 1, 2),
        "full pbc / ambiguous case treated as 3D",
    )


def _axes_for_explicit_dimension(
    atoms: Atoms,
    dimension: int,
) -> tuple[int, ...]:
    """Chooses periodic axes for an explicitly requested dimension."""
    if dimension == 0:
        return ()

    if dimension == 3:
        return (0, 1, 2)

    auto_dim, auto_axes, _ = _auto_periodic_geometry(atoms)
    if auto_dim == dimension and len(auto_axes) == dimension:
        return auto_axes

    pbc_axes = tuple(
        int(i)
        for i in np.where(np.asarray(atoms.pbc, dtype=bool))[0]
    )
    if len(pbc_axes) == dimension:
        return pbc_axes

    if dimension == 1:
        return (0,)

    if dimension == 2:
        return (0, 1)

    raise ValueError(f"Invalid dimension: {dimension}")


def resolve_geometry_mode(
    atoms: Atoms,
    dimension: str,
    active_axes: str,
    active_vec: Sequence[str] | str,
) -> GeometryMode:
    """
    Resolves independently:
      - physical dimensionality;
      - atomic displacement axes;
      - active lattice vectors.

    Thus this is valid:
        dimension=2
        active_axes=xyz
        active_vec=(vx, vy)
    """
    if dimension == "auto":
        dim, periodic_axes, dim_source = _auto_periodic_geometry(
            atoms
        )
    else:
        dim = int(dimension)
        periodic_axes = _axes_for_explicit_dimension(
            atoms, dim
        )
        dim_source = f"dimension={dim} explicit"

    # Only atomic displacements.
    if active_axes == "auto":
        if dim == 0:
            displacement_axes = (0, 1, 2)
            axes_source = "active-axes auto -> xyz for 0D"
        elif periodic_axes:
            displacement_axes = periodic_axes
            axes_source = (
                "active-axes auto -> inferred periodic axes"
            )
        else:
            displacement_axes = (0, 1, 2)
            axes_source = "active-axes auto -> xyz"
    else:
        displacement_axes = parse_axes(active_axes)
        axes_source = "active-axes explicit"

    # Only lattice vectors.
    parsed_vec = parse_active_vec(active_vec)
    if parsed_vec == "auto":
        cell_axes = periodic_axes
        vec_source = (
            "active-vec auto -> inferred periodic vectors"
        )
    elif parsed_vec == "none":
        cell_axes = ()
        vec_source = "active-vec none"
    else:
        cell_axes = parsed_vec
        vec_source = "active-vec explicit"

    if not displacement_axes:
        raise ValueError(
            "No displacement axis was resolved."
        )

    return GeometryMode(
        dimension=dim,
        displacement_axes=tuple(displacement_axes),
        cell_axes=tuple(cell_axes),
        inferred_periodic_axes=tuple(periodic_axes),
        source=f"{dim_source}; {axes_source}; {vec_source}",
    )


def validate_config(cfg: SamplerConfig) -> None:
    if cfg.n_candidates <= 0:
        raise ValueError("--n-candidates must be > 0.")

    if cfg.n_clusters <= 0:
        raise ValueError("--n-clusters must be > 0.")

    if cfg.n_clusters > cfg.n_candidates:
        raise ValueError(
            "--n-clusters cannot exceed --n-candidates."
        )

    if cfg.max_displacement <= 0:
        raise ValueError(
            "--max-displacement must be > 0."
        )

    if cfg.min_modes <= 0:
        raise ValueError("--min-modes must be > 0.")

    if cfg.max_modes < cfg.min_modes:
        raise ValueError(
            "--max-modes must be >= --min-modes."
        )

    if cfg.qmax < 1:
        raise ValueError("--qmax must be >= 1.")

    if cfg.kmeans_batch < cfg.n_clusters:
        raise ValueError(
            "--kmeans-batch must be >= --n-clusters "
            "for the first partial_fit."
        )

    if cfg.amplitude_sampling not in {"fixed", "max"}:
        raise ValueError(
            "--amplitude-sampling must be fixed or max."
        )

    if cfg.cell_delta_rule not in {
        "signed-mean",
        "signed-sum",
    }:
        raise ValueError(
            "--cell-delta-rule must be signed-mean or signed-sum."
        )


def load_reference(path: str, frame: str) -> Atoms:
    """Loads a single reference structure with ASE."""
    if frame == ":":
        raise ValueError(
            "Use --frame N; this sampler uses one reference per run."
        )

    try:
        index: int | str = int(frame)
    except ValueError:
        index = frame

    atoms = read(path, index=index)

    if not isinstance(atoms, Atoms):
        raise TypeError(
            "The read returned multiple structures; use --frame N."
        )

    if len(atoms) == 0:
        raise ValueError("Structure has no atoms.")

    return atoms


def phase_coordinates(atoms: Atoms) -> np.ndarray:
    """
    Coordinates used only for the wave phase.

    Valid 3D cell -> fractional coordinates.
    Missing/degenerate cell -> normalized Cartesian coordinates.
    """
    cell = np.asarray(
        atoms.cell.array, dtype=np.float64
    )

    if np.linalg.matrix_rank(cell) == 3:
        return np.asarray(
            atoms.get_scaled_positions(wrap=True),
            dtype=np.float64,
        )

    positions = np.asarray(
        atoms.positions, dtype=np.float64
    )
    mins = positions.min(axis=0)
    spans = positions.max(axis=0) - mins
    spans[spans < 1.0e-12] = 1.0

    return (positions - mins) / spans


def random_nonzero_k(
    rng: np.random.Generator,
    qmax: int,
    phase_axes: Sequence[int],
) -> np.ndarray:
    """Non-zero integer wavevector k on the active axes for the phase."""
    k = np.zeros(3, dtype=np.int64)

    while True:
        for axis in phase_axes:
            k[axis] = int(
                rng.integers(-qmax, qmax + 1)
            )
        if np.any(k != 0):
            return k


def random_unit_vector_in_subspace(
    rng: np.random.Generator,
    active_axes: Sequence[int],
) -> np.ndarray:
    """
    Isotropic direction in the subspace.

    xyz -> sphere S²
    xy  -> circle S¹
    x   -> +/-x
    etc.
    """
    axes = tuple(int(i) for i in active_axes)
    if not axes:
        raise ValueError("Empty subspace.")

    result = np.zeros(3, dtype=np.float64)

    while True:
        components = rng.normal(size=len(axes))
        norm = float(np.linalg.norm(components))
        if norm > 1.0e-15:
            components /= norm
            break

    for local_index, axis in enumerate(axes):
        result[axis] = components[local_index]

    return result


def _union_axes(
    first: Sequence[int],
    second: Sequence[int],
) -> tuple[int, ...]:
    selected = set(
        int(i) for i in tuple(first) + tuple(second)
    )
    return tuple(
        i for i in range(3) if i in selected
    )


def random_phonon_like_displacement(
    atoms: Atoms,
    rng: np.random.Generator,
    max_disp: float,
    min_modes: int,
    max_modes: int,
    qmax: int,
    amplitude_sampling: str,
    displacement_axes: Sequence[int],
    cell_axes: Sequence[int],
    cell_delta_rule: str,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generates a random phonon-like realization.

    Latent field:
        union(displacement_axes, cell_axes)

    Application:
        positions <- projection onto displacement_axes
        cell      <- projection onto cell_axes

    The scale is determined by the ATOMIC displacements applied so that
    --max-displacement has exactly the requested semantics.
    """
    displacement_axes = tuple(
        int(i) for i in displacement_axes
    )
    cell_axes = tuple(
        int(i) for i in cell_axes
    )

    if not displacement_axes:
        raise ValueError(
            "No active displacement axis."
        )

    latent_axes = _union_axes(
        displacement_axes,
        cell_axes,
    )

    fractional = phase_coordinates(atoms)

    # Keeps the previous convention for the wavevector:
    # k is sampled on the axes of active-axes.
    phase_axes = displacement_axes

    for _attempt in range(100):
        n_modes = int(
            rng.integers(min_modes, max_modes + 1)
        )

        sampled = np.zeros(
            (len(atoms), 3),
            dtype=np.float64,
        )

        for _ in range(n_modes):
            k = random_nonzero_k(
                rng=rng,
                qmax=qmax,
                phase_axes=phase_axes,
            )

            polarization = random_unit_vector_in_subspace(
                rng=rng,
                active_axes=latent_axes,
            )

            phase = float(
                rng.uniform(0.0, 2.0 * np.pi)
            )

            k_norm2 = float(np.dot(k, k))
            mode_amplitude = float(
                rng.uniform(0.2, 1.0)
                / math.sqrt(k_norm2)
            )

            wave = np.cos(
                2.0 * np.pi * (fractional @ k) + phase
            )

            sampled += (
                mode_amplitude
                * wave[:, None]
                * polarization[None, :]
            )

        # Signed sum before drift removal.
        signed_sum = np.sum(sampled, axis=0)

        # Only the allowed components are applied to atoms.
        atomic_sampled = np.zeros_like(sampled)
        atomic_sampled[
            :, list(displacement_axes)
        ] = sampled[
            :, list(displacement_axes)
        ]

        # Remove global translation for N>1.
        # For N=1 it is not removed, because that would zero the entire configuration.
        if len(atoms) > 1:
            masses = np.asarray(
                atoms.get_masses(), dtype=np.float64
            )[:, None]

            center_of_mass_drift = (
                np.sum(
                    masses * atomic_sampled,
                    axis=0,
                    keepdims=True,
                )
                / float(masses.sum())
            )
            centered = (
                atomic_sampled - center_of_mass_drift
            )
        else:
            centered = atomic_sampled.copy()

        inactive_axes = [
            i for i in range(3)
            if i not in displacement_axes
        ]
        if inactive_axes:
            centered[:, inactive_axes] = 0.0

        maximum = float(
            np.linalg.norm(centered, axis=1).max()
        )

        if maximum < 1.0e-12:
            continue

        if amplitude_sampling == "fixed":
            amplitude_fraction = 1.0
        elif amplitude_sampling == "max":
            amplitude_fraction = float(
                rng.uniform(0.15, 1.0)
            )
        else:
            raise ValueError(amplitude_sampling)

        scale = (
            amplitude_fraction
            * max_disp
            / maximum
        )

        displacement = centered * scale

        if cell_delta_rule == "signed-mean":
            raw_cell_delta = (
                signed_sum / float(len(atoms))
            ) * scale
        elif cell_delta_rule == "signed-sum":
            raw_cell_delta = signed_sum * scale
        else:
            raise ValueError(cell_delta_rule)

        cell_delta = np.zeros(
            3, dtype=np.float64
        )

        if cell_axes:
            cell_delta[
                list(cell_axes)
            ] = raw_cell_delta[
                list(cell_axes)
            ]

        return displacement, cell_delta

    raise RuntimeError(
        "Could not generate a non-degenerate displacement "
        "after 100 attempts."
    )


def apply_cell_delta(
    base: Atoms,
    cell_delta: np.ndarray,
) -> Atoms:
    """
    Adds Delta L to the lengths of cell[0], cell[1], cell[2].

    Preserves the direction of each vector and does not scale atomic positions.
    """
    atoms = base.copy()

    old_cell = np.asarray(
        base.cell.array, dtype=np.float64
    )
    old_lengths = np.linalg.norm(
        old_cell, axis=1
    )
    delta = np.asarray(
        cell_delta, dtype=np.float64
    ).reshape(3)

    # Degenerate cells are accepted as long as the null vector is not altered.
    zero_length = old_lengths < 1.0e-12
    if np.any(
        zero_length & (np.abs(delta) > 1.0e-15)
    ):
        raise ValueError(
            "Attempt to modify a null cell vector. "
            "Use --active-vec none/an appropriate subset "
            "or provide a valid cell."
        )

    new_cell = old_cell.copy()
    valid = ~zero_length

    if np.any(valid):
        new_lengths = (
            old_lengths[valid] + delta[valid]
        )

        if np.any(new_lengths <= 1.0e-8):
            raise ValueError(
                "Perturbation produced an invalid cell length."
            )

        new_cell[valid] *= (
            new_lengths / old_lengths[valid]
        )[:, None]

    atoms.set_cell(
        new_cell,
        scale_atoms=False,
    )

    return atoms


def feature_width(
    n_atoms: int,
    displacement_axes: Sequence[int],
    cell_axes: Sequence[int],
) -> int:
    return (
        len(cell_axes)
        + n_atoms * len(displacement_axes)
    )


def pack_feature(
    displacement: np.ndarray,
    cell_delta: np.ndarray,
    displacement_axes: Sequence[int],
    cell_axes: Sequence[int],
) -> np.ndarray:
    """
    Feature:
        [cell_delta only on active-vec]
        +
        [displacements only on active-axes]
    """
    displacement_axes = tuple(
        int(i) for i in displacement_axes
    )
    cell_axes = tuple(
        int(i) for i in cell_axes
    )

    parts: list[np.ndarray] = []

    if cell_axes:
        parts.append(
            np.asarray(
                cell_delta, dtype=np.float32
            )[list(cell_axes)]
        )

    parts.append(
        np.asarray(
            displacement, dtype=np.float32
        )[
            :, list(displacement_axes)
        ].ravel()
    )

    return np.concatenate(parts).astype(
        np.float32, copy=False
    )


def unpack_feature(
    raw_feature: np.ndarray,
    n_atoms: int,
    displacement_axes: Sequence[int],
    cell_axes: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    displacement_axes = tuple(
        int(i) for i in displacement_axes
    )
    cell_axes = tuple(
        int(i) for i in cell_axes
    )

    n_cell = len(cell_axes)
    n_disp = len(displacement_axes)

    raw = np.asarray(
        raw_feature, dtype=np.float64
    )

    cell_delta = np.zeros(
        3, dtype=np.float64
    )
    if n_cell:
        cell_delta[
            list(cell_axes)
        ] = raw[:n_cell]

    compact_displacement = raw[
        n_cell:
    ].reshape(
        n_atoms,
        n_disp,
    )

    displacement = np.zeros(
        (n_atoms, 3),
        dtype=np.float64,
    )
    displacement[
        :, list(displacement_axes)
    ] = compact_displacement

    return displacement, cell_delta


def scaled_feature_batch(
    raw: np.ndarray,
    n_cell_features: int,
    cell_feature_scale: float,
) -> np.ndarray:
    value = np.asarray(
        raw, dtype=np.float32
    ).copy()

    if n_cell_features > 0:
        value[
            :, :n_cell_features
        ] *= float(cell_feature_scale)

    return value


def generate_candidates(
    base: Atoms,
    cfg: SamplerConfig,
    geometry: GeometryMode,
    feature_path: Path,
) -> np.memmap:
    shape = (
        cfg.n_candidates,
        feature_width(
            n_atoms=len(base),
            displacement_axes=geometry.displacement_axes,
            cell_axes=geometry.cell_axes,
        ),
    )

    feature_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    features = np.memmap(
        feature_path,
        mode="w+",
        dtype="float32",
        shape=shape,
    )

    rng = np.random.default_rng(cfg.seed)

    print(
        f"Generating {cfg.n_candidates} candidates"
    )
    print(
        f"  active-axes : {geometry.axis_string}"
    )
    print(
        f"  active-vec  : {geometry.cell_vec_string}"
    )
    print(
        f"  dimension   : {geometry.dimension}"
    )
    print(
        f"  resolution  : {geometry.source}"
    )

    for index in range(cfg.n_candidates):
        displacement, cell_delta = (
            random_phonon_like_displacement(
                atoms=base,
                rng=rng,
                max_disp=cfg.max_displacement,
                min_modes=cfg.min_modes,
                max_modes=cfg.max_modes,
                qmax=cfg.qmax,
                amplitude_sampling=cfg.amplitude_sampling,
                displacement_axes=geometry.displacement_axes,
                cell_axes=geometry.cell_axes,
                cell_delta_rule=cfg.cell_delta_rule,
            )
        )

        features[index] = pack_feature(
            displacement=displacement,
            cell_delta=cell_delta,
            displacement_axes=geometry.displacement_axes,
            cell_axes=geometry.cell_axes,
        )

        if (
            (index + 1) % 10_000 == 0
            or index + 1 == cfg.n_candidates
        ):
            print(
                f"  candidates: "
                f"{index + 1}/{cfg.n_candidates}"
            )

    features.flush()
    return features


def reconstruct_candidate(
    base: Atoms,
    raw_feature: np.ndarray,
    cfg: SamplerConfig,
    geometry: GeometryMode,
    candidate_index: int,
    cluster_index: int,
    distance_to_centroid: float,
) -> Atoms:
    displacement, cell_delta = unpack_feature(
        raw_feature=raw_feature,
        n_atoms=len(base),
        displacement_axes=geometry.displacement_axes,
        cell_axes=geometry.cell_axes,
    )

    atoms = apply_cell_delta(
        base=base,
        cell_delta=cell_delta,
    )

    atoms.positions += displacement

    if np.any(atoms.pbc):
        atoms.wrap()

    old_lengths = np.asarray(
        base.cell.lengths(), dtype=np.float64
    )
    new_lengths = np.asarray(
        atoms.cell.lengths(), dtype=np.float64
    )

    atoms.info["config_type"] = "phonon_kmeans_selected"
    atoms.info["candidate_index"] = int(candidate_index)
    atoms.info["kmeans_cluster"] = int(cluster_index)
    atoms.info["distance_to_centroid"] = float(
        distance_to_centroid
    )

    atoms.info[
        "sampling_method"
    ] = "stochastic_phonon_like_superposition"

    atoms.info[
        "selection_method"
    ] = "MiniBatchKMeans_nearest_real_candidate"

    atoms.info[
        "reference_fixed_atom_indexing"
    ] = True

    atoms.info["dimension"] = int(
        geometry.dimension
    )
    atoms.info[
        "active_displacement_axes"
    ] = geometry.axis_string
    atoms.info[
        "active_cell_vectors"
    ] = geometry.cell_vec_string
    atoms.info[
        "inferred_periodic_axes"
    ] = geometry.periodic_axis_string
    atoms.info[
        "geometry_resolution"
    ] = geometry.source

    atoms.info[
        "requested_max_displacement_A"
    ] = float(cfg.max_displacement)

    atoms.info[
        "actual_max_displacement_A"
    ] = float(
        np.linalg.norm(
            displacement, axis=1
        ).max()
    )

    atoms.info[
        "cell_delta_rule"
    ] = cfg.cell_delta_rule

    atoms.info[
        "cell_delta_A"
    ] = np.asarray(
        cell_delta, dtype=np.float64
    )

    atoms.info[
        "cell_lengths_before_A"
    ] = old_lengths

    atoms.info[
        "cell_lengths_after_A"
    ] = new_lengths

    atoms.info[
        "generation_n_candidates"
    ] = int(cfg.n_candidates)

    atoms.info[
        "generation_n_clusters"
    ] = int(cfg.n_clusters)

    atoms.info[
        "generation_seed"
    ] = int(cfg.seed)

    return atoms


def select_representatives(
    base: Atoms,
    features: np.memmap,
    cfg: SamplerConfig,
    geometry: GeometryMode,
) -> tuple[
    list[Atoms],
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    try:
        from sklearn.cluster import MiniBatchKMeans
    except ImportError as exc:
        raise SystemExit(
            "scikit-learn is not installed. "
            "Install it with: pip install scikit-learn"
        ) from exc

    n_cell_features = len(
        geometry.cell_axes
    )

    model = MiniBatchKMeans(
        n_clusters=cfg.n_clusters,
        batch_size=cfg.kmeans_batch,
        n_init=3,
        random_state=cfg.seed,
        reassignment_ratio=0.01,
    )

    print(
        f"Fitting MiniBatchKMeans: "
        f"K={cfg.n_clusters}, batch={cfg.kmeans_batch}"
    )

    for begin in range(
        0,
        len(features),
        cfg.kmeans_batch,
    ):
        end = min(
            begin + cfg.kmeans_batch,
            len(features),
        )

        batch = scaled_feature_batch(
            raw=features[begin:end],
            n_cell_features=n_cell_features,
            cell_feature_scale=cfg.cell_feature_scale,
        )

        model.partial_fit(batch)

    best_distance = np.full(
        cfg.n_clusters,
        np.inf,
        dtype=np.float64,
    )

    best_index = np.full(
        cfg.n_clusters,
        -1,
        dtype=np.int64,
    )

    print(
        "Finding the real candidate closest "
        "to each centroid..."
    )

    for begin in range(
        0,
        len(features),
        cfg.kmeans_batch,
    ):
        end = min(
            begin + cfg.kmeans_batch,
            len(features),
        )

        batch_raw = np.asarray(
            features[begin:end]
        )

        batch = scaled_feature_batch(
            raw=batch_raw,
            n_cell_features=n_cell_features,
            cell_feature_scale=cfg.cell_feature_scale,
        )

        labels = model.predict(batch)

        distances = np.sum(
            (
                batch
                - model.cluster_centers_[labels]
            ) ** 2,
            axis=1,
        )

        for local_index, (
            label,
            distance,
        ) in enumerate(
            zip(labels, distances)
        ):
            label = int(label)
            distance = float(distance)

            if distance < best_distance[label]:
                best_distance[label] = distance
                best_index[label] = (
                    begin + local_index
                )

    selected: list[Atoms] = []

    for cluster_index in range(
        cfg.n_clusters
    ):
        candidate_index = int(
            best_index[cluster_index]
        )

        if candidate_index < 0:
            continue

        selected.append(
            reconstruct_candidate(
                base=base,
                raw_feature=np.asarray(
                    features[candidate_index]
                ),
                cfg=cfg,
                geometry=geometry,
                candidate_index=candidate_index,
                cluster_index=cluster_index,
                distance_to_centroid=float(
                    best_distance[cluster_index]
                ),
            )
        )

    return (
        selected,
        best_index,
        best_distance,
        np.asarray(
            model.cluster_centers_,
            dtype=np.float32,
        ),
    )


def write_metadata(
    path: Path,
    cfg: SamplerConfig,
    geometry: GeometryMode,
    n_selected: int,
) -> None:
    data = {
        "config": asdict(cfg),
        "resolved_geometry": {
            "dimension": geometry.dimension,
            "active_axes": geometry.axis_string,
            "active_vec": geometry.cell_vec_string,
            "inferred_periodic_axes": (
                geometry.periodic_axis_string
            ),
            "source": geometry.source,
        },
        "n_selected": int(n_selected),
        "method": {
            "generation": (
                "stochastic phonon-like correlated displacements"
            ),
            "atomic_displacement_space": "--active-axes",
            "cell_vector_space": "--active-vec",
            "selection": (
                "MiniBatchKMeans + nearest real candidate per cluster"
            ),
            "feature": (
                "signed cell delta on active-vec "
                "+ displacements on active-axes"
            ),
        },
        "reviewer_relevant_notes": [
            (
                "Cell vectors can be perturbed independently from "
                "atomic displacement components, allowing lattice-strain "
                "sampling."
            ),
            (
                "The clustering representation assumes a fixed reference "
                "orientation and fixed atom indexing; it is not generally "
                "rotation/permutation invariant."
            ),
        ],
    }

    path.write_text(
        json.dumps(
            data,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generates phonon-like configurations and selects "
            "representatives with MiniBatchKMeans, saving them as extxyz."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Graphene / 2D with vacuum along z:
  python phonon_kmeans_sampler_v2.py graphene.cif \
      --active-axes xyz \
      --active-vec vx vy \
      --n-candidates 100000 \
      --n-clusters 100 \
      --max-displacement 0.25 \
      --output selected.extxyz
""",
    )

    parser.add_argument(
        "input",
        help=(
            "Input structure: CIF, POSCAR/VASP, "
            "extxyz, xyz, etc."
        ),
    )

    parser.add_argument(
        "-o",
        "--output",
        default="selected.extxyz",
        help="Final extxyz file.",
    )

    parser.add_argument(
        "--workdir",
        default="phonon_kmeans_work",
        help="Working directory.",
    )

    parser.add_argument(
        "--frame",
        default="0",
        help="Frame for multi-frame files. Default: 0",
    )

    parser.add_argument(
        "--n-candidates",
        type=int,
        default=100_000,
        help="Number of candidates. Default: 100000",
    )

    parser.add_argument(
        "--n-clusters",
        type=int,
        default=100,
        help="Number of final clusters. Default: 100",
    )

    parser.add_argument(
        "--max-displacement",
        type=float,
        default=0.25,
        help=(
            "Maximum atomic displacement magnitude in Å. "
            "Default: 0.25"
        ),
    )

    parser.add_argument(
        "--amplitude-sampling",
        choices=("fixed", "max"),
        default="fixed",
        help=(
            "fixed: the largest displacement reaches max-displacement; "
            "max: sample 15-100% of that value."
        ),
    )

    parser.add_argument(
        "--min-modes",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--max-modes",
        type=int,
        default=12,
    )

    parser.add_argument(
        "--qmax",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--kmeans-batch",
        type=int,
        default=2048,
    )

    parser.add_argument(
        "--cell-feature-scale",
        type=float,
        default=10.0,
        help=(
            "Multiplicative weight for the cell part in the KMeans feature. "
            "Default: 10."
        ),
    )

    parser.add_argument(
        "--dimension",
        choices=("auto", "0", "1", "2", "3"),
        default="auto",
        help=(
            "Physical dimensionality for inference/metadata. "
            "It does not restrict active-axes or active-vec."
        ),
    )

    parser.add_argument(
        "--active-axes",
        default="auto",
        help=(
            "Components of ATOMIC displacements: "
            "auto, x, y, z, xy, xz, yz, xyz. "
            "xyz -> sphere; xy -> circle."
        ),
    )

    parser.add_argument(
        "--active-vec",
        nargs="+",
        default=["auto"],
        metavar="V",
        help=(
            "LATTICE vectors that may vary: "
            "vx vy vz, any subset, auto or none. "
            "Ex.: --active-vec vx vy"
        ),
    )

    parser.add_argument(
        "--cell-delta-rule",
        choices=("signed-mean", "signed-sum"),
        default="signed-mean",
        help=(
            "signed-mean=sum(u)/N (default); "
            "signed-sum=raw sum."
        ),
    )

    parser.add_argument(
        "--keep-features",
        action="store_true",
        help="Keeps candidate_features.dat.",
    )

    return parser


def main(
    argv: Sequence[str] | None = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    cfg = SamplerConfig(
        input=args.input,
        output=args.output,
        workdir=args.workdir,
        n_candidates=args.n_candidates,
        n_clusters=args.n_clusters,
        max_displacement=args.max_displacement,
        amplitude_sampling=args.amplitude_sampling,
        min_modes=args.min_modes,
        max_modes=args.max_modes,
        qmax=args.qmax,
        seed=args.seed,
        kmeans_batch=args.kmeans_batch,
        cell_feature_scale=args.cell_feature_scale,
        active_axes=args.active_axes,
        active_vec=tuple(args.active_vec),
        dimension=args.dimension,
        cell_delta_rule=args.cell_delta_rule,
        frame=args.frame,
        keep_features=args.keep_features,
    )

    validate_config(cfg)

    input_path = Path(
        cfg.input
    ).expanduser().resolve()

    if not input_path.exists():
        raise FileNotFoundError(input_path)

    output_path = Path(
        cfg.output
    ).expanduser().resolve()

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    workdir = Path(
        cfg.workdir
    ).expanduser().resolve()

    workdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    base = load_reference(
        str(input_path),
        cfg.frame,
    )

    geometry = resolve_geometry_mode(
        atoms=base,
        dimension=cfg.dimension,
        active_axes=cfg.active_axes,
        active_vec=cfg.active_vec,
    )

    print("Reference:")
    print(f"  file                 : {input_path}")
    print(f"  atoms                : {len(base)}")
    print(
        "  pbc                  : "
        f"{tuple(bool(x) for x in base.pbc)}"
    )
    print(
        "  cell lengths (Å)     : "
        f"{base.cell.lengths().tolist()}"
    )
    print(
        f"  physical dimension   : {geometry.dimension}"
    )
    print(
        "  atomic displacements : "
        f"{geometry.axis_string}"
    )
    print(
        "  active vectors       : "
        f"{geometry.cell_vec_string}"
    )
    print(
        "  inferred periodicity : "
        f"{geometry.periodic_axis_string}"
    )
    print(
        f"  resolution           : {geometry.source}"
    )

    base.info[
        "sampler_dimension"
    ] = int(geometry.dimension)

    base.info[
        "sampler_active_displacement_axes"
    ] = geometry.axis_string

    base.info[
        "sampler_active_cell_vectors"
    ] = geometry.cell_vec_string

    feature_path = (
        workdir / "candidate_features.dat"
    )

    features = generate_candidates(
        base=base,
        cfg=cfg,
        geometry=geometry,
        feature_path=feature_path,
    )

    (
        selected,
        selected_indices,
        distances,
        centers,
    ) = select_representatives(
        base=base,
        features=features,
        cfg=cfg,
        geometry=geometry,
    )

    write(
        output_path,
        selected,
        format="extxyz",
    )

    np.save(
        workdir / "selected_indices.npy",
        selected_indices,
    )

    np.save(
        workdir / "distance_to_centroid.npy",
        distances,
    )

    np.save(
        workdir / "cluster_centers.npy",
        centers,
    )

    write_metadata(
        path=workdir / "sampler_metadata.json",
        cfg=cfg,
        geometry=geometry,
        n_selected=len(selected),
    )

    del features

    if not cfg.keep_features:
        try:
            os.remove(feature_path)
        except OSError:
            pass

    print()
    print("Completed.")
    print(f"  selected     : {len(selected)}")
    print(f"  final extxyz : {output_path}")
    print(
        "  metadata     : "
        f"{workdir / 'sampler_metadata.json'}"
    )
    print(
        "  indices      : "
        f"{workdir / 'selected_indices.npy'}"
    )

    if len(selected) != cfg.n_clusters:
        print(
            f"WARNING: {len(selected)} structures were saved "
            f"for {cfg.n_clusters} clusters.",
            file=sys.stderr,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
