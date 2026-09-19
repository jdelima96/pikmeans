<p align="center">
  <img src="docs/logo.png" alt="" width="200">
</p>


# PI-kmeans

**Phonon-Inspired k-means sampling of training configurations for machine-learned interatomic potentials.**

PI-kmeans builds a compact, diverse training set from a *single relaxed reference structure*, with no
preliminary force constants and no molecular dynamics. It works in two stages:

1. **Generation** — a large pool of candidate configurations is produced by superposing random plane
   waves that are commensurate with the simulation cell (*phonon-inspired* distortions), optionally
   combined with a correlated change of the lattice-vector lengths.
2. **Selection** — the pool is clustered with MiniBatchKMeans in the space of the distortions
   themselves, and the **real candidate closest to each centroid** is kept. Redundant distortions
   collapse into the same cluster; rare but distinct ones keep their own.

The result is written as an extended-XYZ file ready to be fed to a DFT workflow (FHI-aims, VASP, QE, ...)
and then to a MLIP training pipeline (MACE, NequIP, GAP, ...).

---

## Repository layout

```
.
├── examples/graphene/
│    └── dataset_0.20/       
│       ├── graphene_4x4.in
│       ├── run_pikmeans.sh
│       └── README.md
├── src/
│   └── pikmeans.py
│   └── plot_pikmeans_analysis.py
└── README.md
```

---

## Installation

PI-kmeans is a single script with three dependencies:

```bash
pip install ase numpy scikit-learn
```

Python 3.10+ is required (the code uses PEP 604 type unions and `dataclasses`).

Clone and run directly:

```bash
git clone https://github.com/<user>/pikmeans.git
cd pikmeans
python src/pikmeans.py --help
```

---

## Quick start

Graphene monolayer with vacuum along **z** — atoms are free to move in all three directions
(including out-of-plane flexural distortions), but the vacuum vector **c** stays frozen:

```bash
python src/pikmeans.py examples/graphene/graphene.cif \
    --active-axes xyz \
    --active-vec vx vy \
    --n-candidates 100000 \
    --n-clusters 100 \
    --max-displacement 0.25 \
    --amplitude-sampling max \
    --output selected.extxyz
```

This generates 100 000 candidates, clusters them into 100 groups, and writes the 100 representative
structures to `selected.extxyz`.

A bulk 3D crystal, sampling all three lattice vectors:

```bash
python src/pikmeans.py POSCAR \
    --active-axes xyz \
    --active-vec vx vy vz \
    --n-clusters 200
```

A molecule (no cell perturbation):

```bash
python src/pikmeans.py molecule.xyz \
    --active-axes xyz \
    --active-vec none
```

---

## How it works

### Atomic displacements

For each candidate, `M ~ U{min_modes, max_modes}` plane waves are superposed at the fractional
coordinates `s_i` of the reference:

```
w_i = Σ_m  A_m · cos( 2π k_m · s_i + φ_m ) · ê_m
```

* `k_m` — integer wavevector, drawn uniformly in `[-qmax, qmax]` on the active axes, `k = 0` excluded.
  Because `k` is an integer triplet, the displacement field is **lattice-periodic by construction**:
  it is fully commensurate with the periodic boundary conditions, with no discontinuity across cell faces.
* `ê_m` — polarization, isotropic on the unit sphere of the active subspace (sphere `S²` for `xyz`,
  circle `S¹` for `xy`/`xz`/`yz`, `±x̂` for a single axis).
* `φ_m ~ U(0, 2π)`, `A_m = η_m / |k_m|` with `η_m ~ U(0.2, 1)` — the `1/|k|` weight favours
  long-wavelength, acoustic-like distortions while still admitting short-wavelength ones.

The field is then projected onto the active axes, made free of rigid-body translation by removing its
mass-weighted mean, and rescaled so that the **largest single-atom displacement** equals
`f · max_displacement` (`f = 1` for `fixed`, `f ~ U(0.15, 1)` for `max`).

### Lattice vectors

The lattice degrees of freedom are driven by the homogeneous (`k → 0`) part of the *same* realisation —
precisely the component that drift removal strips from the atomic displacements. With
`W = Σ_i w_i` and the scale factor `λ`:

```
ΔL_α = λ · (W_α / N)     # signed-mean (default)
ΔL_α = λ ·  W_α          # signed-sum
```

Each active lattice vector is then rescaled along its own direction:

```
a_α' = (1 + ΔL_α / |a_α|) · a_α        ⇒  ε_αα = ΔL_α / |a_α|
```

This is a **purely normal (diagonal) strain in the lattice-vector basis**: cell angles are preserved and
no shear is generated. Atomic positions are **not** affinely rescaled with the cell, so each candidate
combines a homogeneous strain with an independent internal distortion.

> Note: `vx`, `vy`, `vz` select lattice vectors **a**, **b**, **c** — not Cartesian directions.
> The two coincide only for an orthogonal cell.

### Clustering

Each candidate is encoded as

```
x = [ c · ΔL_α  for α in active-vec ] ⊕ [ u_iβ  for i in atoms, β in active-axes ]
```

with dimensionality `|active-vec| + N · |active-axes|`, and `c = --cell-feature-scale`. MiniBatchKMeans
minimises the standard inertia `Σ_k Σ_{x∈C_k} ‖x − μ_k‖²`; the representative of cluster `k` is the real
candidate minimising `‖x_j − μ_k‖²`. Centroids themselves are *never* written out — averaging
displacement fields would attenuate exactly the distortions the training set is meant to contain.

### Symmetries

| Symmetry | Status |
|---|---|
| Translation | **Invariant.** Absolute positions are never used; only displacements relative to a fixed reference, with the mass-weighted drift removed and `k = 0` excluded. |
| Rotation | **Not invariant.** The feature is expressed in the fixed Cartesian frame of the reference. |
| Permutation | **Not invariant.** Atom indexing is fixed by the reference and never permuted. |

This is a deliberate design choice, not an oversight: all candidates derive from one reference structure,
in one orientation, with one atom ordering, so configurations differing by a rotation or a relabelling
never arise within a pool and the metric stays well defined. The descriptor should **not** be reused to
compare configurations coming from different references, orientations, or atom orderings — that would
require a rotation- and permutation-invariant descriptor.

---

## Command-line reference

### Positional argument

| Argument | Description |
|---|---|
| `input` | Reference structure. Any format ASE can read: CIF, POSCAR/VASP, extxyz, xyz, PDB, ... The structure should be **relaxed**, since all candidates are distortions of it. |

### Input / output

| Option | Type | Default | Description |
|---|---|---|---|
| `-o`, `--output` | path | `selected.extxyz` | Final extended-XYZ file with the `K` selected structures. Generation metadata is stored in each frame's `info` dictionary. |
| `--workdir` | path | `phonon_kmeans_work` | Working directory for the candidate feature memmap and the diagnostic `.npy`/`.json` files. Created if absent. |
| `--frame` | int/str | `0` | Frame index for multi-frame input files. One reference per run — `:` is rejected on purpose. |
| `--keep-features` | flag | off | Keep `candidate_features.dat` (the full candidate pool) after the run. Required if you want to re-analyse or re-cluster the pool later; it can be large (`n_candidates × d_feat × 4` bytes). |

### Pool size and selection

| Option | Type | Default | Description |
|---|---|---|---|
| `--n-candidates` | int | `100000` | Size of the candidate pool. Larger pools give the clustering more material to pick from and improve coverage; cost is linear and cheap (no DFT involved). |
| `--n-clusters` | int | `100` | Number of clusters `K` = number of structures written out = size of your training set. Must satisfy `K ≤ n_candidates`. |
| `--kmeans-batch` | int | `2048` | MiniBatchKMeans batch size, also the streaming chunk size for both passes over the pool. Must be `≥ n_clusters` so the first `partial_fit` can initialise all centroids. Larger batches → more stable centroids, more memory. |
| `--seed` | int | `42` | Seed for the NumPy generator and for `MiniBatchKMeans`. Fixing it makes a run bit-for-bit reproducible. |

### Distortion amplitude

| Option | Type | Default | Description |
|---|---|---|---|
| `--max-displacement` | float (Å) | `0.25` | Displacement budget: the **largest single-atom displacement** in a candidate, in Å. Rule of thumb: 0.1–0.15 Å for a near-equilibrium training set, 0.2–0.3 Å for a set that must support finite-temperature MD, larger only if you intend to sample strongly anharmonic regions. |
| `--amplitude-sampling` | `fixed` \| `max` | `fixed` | `fixed`: every candidate saturates the budget, producing a shell of configurations at constant maximum distortion. `max`: the budget is multiplied by `U(0.15, 1)`, filling the interior of that shell — preferable when the potential must be accurate near equilibrium as well as far from it. |

### Phonon-inspired mode spectrum

| Option | Type | Default | Description |
|---|---|---|---|
| `--min-modes` | int | `3` | Lower bound for the number of superposed plane waves per candidate. |
| `--max-modes` | int | `12` | Upper bound. More modes → smoother, more "thermal-looking" fields with less single-wave character; fewer modes → cleaner, more mode-specific distortions. Must satisfy `max_modes ≥ min_modes`. |
| `--qmax` | int | `4` | Cutoff for the integer wavevector components. Sets the shortest sampled wavelength, `λ_min ≈ min_α ‖a_α‖ / qmax`. Keep `λ_min` comfortably above the nearest-neighbour distance, otherwise you sample distortions the supercell cannot represent physically. For small cells, use `qmax = 2–3`. |

### Active degrees of freedom

| Option | Type | Default | Description |
|---|---|---|---|
| `--active-axes` | `auto` \| `x` \| `y` \| `z` \| `xy` \| `xz` \| `yz` \| `xyz` | `auto` | Cartesian components along which **atoms** may move. Controls the polarization subspace: `xyz` → sphere, two axes → circle, one axis → `±` that axis. `auto` falls back to the inferred periodic axes (or `xyz` for 0D). |
| `--active-vec` | subset of `vx vy vz`, or `auto`, or `none` | `auto` | **Lattice vectors** whose length may change: `vx` = **a** = `cell[0]`, `vy` = **b** = `cell[1]`, `vz` = **c** = `cell[2]`. Accepts space- or comma-separated lists (`--active-vec vx vy` or `--active-vec vx,vy`). `none` freezes the cell entirely; `auto` uses the inferred periodic vectors. `auto`/`none` cannot be combined with explicit vectors. |
| `--dimension` | `auto` \| `0` \| `1` \| `2` \| `3` | `auto` | Physical dimensionality, used **only** for periodicity inference and metadata. It never overrides an explicit `--active-axes` or `--active-vec`. |
| `--cell-delta-rule` | `signed-mean` \| `signed-sum` | `signed-mean` | How `ΔL` is derived from the signed sum of the latent field. `signed-mean` (`ΣW/N`) keeps the strain magnitude independent of supercell size; `signed-sum` lets it grow extensively with `N` and is rarely what you want. |
| `--cell-feature-scale` | float | `10.0` | Multiplicative weight applied to the `\|active-vec\|` cell entries of the clustering feature. Without it, those few entries would be swamped by the `N·\|active-axes\|` displacement entries in the Euclidean metric. Increase it to make the clustering resolve **strain** diversity more finely, decrease it to prioritise internal-distortion diversity. |

### Choosing `--active-axes` and `--active-vec` by dimensionality

| System | `--active-axes` | `--active-vec` | Feature dimension |
|---|---|---|---|
| Bulk crystal (3D) | `xyz` | `vx vy vz` | `3 + 3N` |
| Monolayer, vacuum along z (2D) | `xyz` | `vx vy` | `2 + 3N` |
| Strictly planar 2D model | `xy` | `vx vy` | `2 + 2N` |
| Nanotube / nanoribbon along **a** (1D) | `xyz` | `vx` | `1 + 3N` |
| Molecule / cluster (0D) | `xyz` | `none` | `3N` |

For 2D materials, **do not** include the vacuum vector in `--active-vec`: the vacuum thickness is a
numerical convergence parameter, not a physical degree of freedom, and sampling it only pollutes the
training set. Atoms, however, *should* keep `z` in `--active-axes` so that flexural (ZA) distortions
are represented.

### Automatic inference (`auto`)

When `--dimension`, `--active-axes` or `--active-vec` are left on `auto`, the code infers periodicity
conservatively:

1. ASE `pbc` flags are respected whenever 0, 1 or 2 axes are periodic.
2. For fully periodic cells, a vacuum heuristic is applied: one vector at least 10 Å long and more than
   1.5× longer than the others → 2D slab; two vectors at least 10 Å long with a ratio above 1.8 relative
   to the shortest → 1D.
3. Anything ambiguous falls back to the 3D treatment.

The resolved geometry and the reason for it are printed at startup and stored in the metadata. **Always
check this line** — for low-dimensional systems it is safer to set both flags explicitly.

---

## Outputs

| File | Description |
|---|---|
| `<output>.extxyz` | The `K` selected structures, with full per-frame metadata. |
| `<workdir>/selected_indices.npy` | `int64[K]` — index in the candidate pool of each cluster's representative (`-1` for an empty cluster). |
| `<workdir>/distance_to_centroid.npy` | `float64[K]` — squared distance from each representative to its centroid, in the scaled feature metric. A useful diagnostic: large values flag sparsely populated clusters. |
| `<workdir>/cluster_centers.npy` | `float32[K, d_feat]` — the centroids themselves. |
| `<workdir>/sampler_metadata.json` | Full configuration, resolved geometry, and method description. |
| `<workdir>/candidate_features.dat` | The candidate pool (only with `--keep-features`). |

Per-frame keys written to `atoms.info` include `kmeans_cluster`, `candidate_index`,
`distance_to_centroid`, `requested_max_displacement_A`, `actual_max_displacement_A`, `cell_delta_A`,
`cell_lengths_before_A`, `cell_lengths_after_A`, `active_displacement_axes`, `active_cell_vectors`,
`inferred_periodic_axes`, `geometry_resolution`, and `generation_seed` — enough to trace the provenance
of every structure in the training set.

---

## Validation rules

The run aborts early with a clear message if:

* `n_candidates ≤ 0`, `n_clusters ≤ 0`, or `n_clusters > n_candidates`;
* `max_displacement ≤ 0`, `min_modes ≤ 0`, `max_modes < min_modes`, or `qmax < 1`;
* `kmeans_batch < n_clusters`;
* a perturbation would produce a non-positive lattice length, or `--active-vec` targets a null cell vector.

---

## Scope and limitations

* The modes are **phonon-inspired**, not eigenvectors of a dynamical matrix. No phonon DOS and no
  Boltzmann weighting at a target temperature are used. The goal is broad, cheap coverage of smooth
  correlated distortions — including ones that are rare in an equilibrium trajectory but that a
  potential will meet during extrapolative MD.
* Only **normal strain** is sampled. Cell angles never change, so shear components (`C44`, `C66`, ...)
  are not directly informed by this scheme; supplement the training set separately if they matter.
* The clustering metric is not rotation- or permutation-invariant (see *Symmetries* above).
* Cost is dominated by candidate generation, which is `O(n_candidates · N · M)`; clustering is
  `O(n_candidates · K · d_feat)` per pass, against `O(n²)` for pairwise schemes such as
  farthest-point sampling.

---

## Citation

If you use PI-kmeans in published work, please cite:

```bibtex
@article{pikmeans,
  title   = {<paper title>},
  author  = {<authors>},
  journal = {<journal>},
  year    = {<year>},
  doi     = {<doi>}
}
```

## License

MIT

