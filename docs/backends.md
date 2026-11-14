# Making the workflow licence-free

Three stages of the pipeline currently require a Schrödinger licence. Everything
else — sampling, the pre-docking gates, selection, the archive, training-data
preparation and fine-tuning — is already open-source. This note records what
each licensed stage does, what could replace it, and what would change in the
results. It is a design note, not a description of implemented code.

The intended seam is a backend option per stage, defaulting to the current
behaviour so existing runs are unaffected:

```
--ligprep_backend      {ligprep, rdkit}
--docking_backend      {glide, smina, vina}
--interaction_backend  {schrodinger, prolif}
```

## 1. Ligand preparation — LigPrep + Epik

**Now.** `ligprep.py` runs LigPrep to enumerate ionization states and tautomers
with Epik at pH 7.0 ± 1.0, builds 3D structures with OPLS4, and enumerates up to
eight stereoisomers. Every variant becomes a separate candidate.

**Open-source route.** RDKit `EnumerateStereoisomers` for stereochemistry,
[Dimorphite-DL](https://durrantlab.pitt.edu/dimorphite-dl/) for pH-dependent
protonation states, RDKit `TautomerEnumerator` for tautomers, and ETKDGv3
embedding followed by MMFF94 optimisation for 3D coordinates.

**What changes.** The variant set itself. Epik and Dimorphite-DL do not agree on
every protonation state, and MMFF geometries differ from OPLS4 ones. Downstream
counts will not reproduce the paper exactly. This is the stage where results
diverge most, because it decides how many candidates each generated molecule
contributes.

## 2. Docking — Glide SP

**Now.** `docking.py` runs Glide SP with OPLS4, enhanced sampling 4, up to 100
poses in post-docking, 5 retained per variant, and a **receptor H-bond
constraint** required of the final solutions (`USE_CONS`, `NREQUIRED_CONS ALL`).

**Open-source route.** [smina](https://sourceforge.net/projects/smina/) or
[gnina](https://github.com/gnina/gnina) (CNN rescoring), or AutoDock Vina /
QuickVina2. A box replaces the Glide grid; `--autobox_ligand` with the reference
ligand is the closest equivalent to how the grid was defined here.

**The constraint is the interesting part — and it is already handled.** The Vina
family has no receptor H-bond constraint. But `docking.py` *already* applies an
independent, geometry-based ASP114 salt-bridge check to every pose after
docking, separately from the Glide constraint. So an open-source backend can
dock freely and let that existing pose-level gate do the work: free docking plus
post-hoc filtering, which is behaviourally close to constrained docking with
`GLIDE_CONS_FINALONLY True`, at the cost of wasting sampling effort on poses
that will be discarded. Nothing in the gate logic needs to change.

**What changes.** The docking-score gate. `−8.687` is a Glide SP number and is
meaningless for a Vina-family scoring function. The threshold must be
recalibrated with the same recipe: cross-dock the reference ligand into
independent structures of the same target with the new backend, and take the
mean minus one standard deviation. Making that recipe a small helper script is
worth doing, since it is the only gate value that cannot simply be copied.

## 3. Interaction detection — Schrödinger `structutils`

**Now.** `controlled_interaction_worker.py` runs under `$SCHRODINGER/run
python3` and detects explicit geometric interaction classes (`PiPi_FTF`,
`PiPi_ETF`, `HB_geom_Donor`, `HB_geom_Acceptor`, `PiCation`, `HalogenBond`,
`AromaticHBond`, `SaltBridge`), reporting the receptor residue for each hit.

**Open-source route.** [ProLIF](https://prolif.readthedocs.io/) or
[PLIP](https://github.com/pharmai/plip). ProLIF is the better fit: it is
RDKit-based, detects face-to-face and edge-to-face π-stacking as distinct
classes, and already names interactions by residue — which maps directly onto
the `RES:CHAIN:NUM|TYPE` interface `controlled_interaction.py` expects. The
replacement is essentially a new worker script emitting the same
`residue,interaction` CSV; the calling code need not change.

**What changes.** Little, conceptually, but the geometric criteria differ in
detail (ring-centroid distance and angle cut-offs), so a pose can be called
edge-to-face by one tool and not the other. The thresholds are already exposed
as CLI options (`--pipi_etf_max_dist`, `--pipi_etf_min_angle`, and so on), which
makes them straightforward to align.

## Not in the loop

PharmScreen (molecular-field similarity), MM-GBSA (binding-energy estimates) and
Maestro interaction fingerprints were used to **characterise** the generated
molecules after the fact. They are not part of the active-learning loop and are
not needed to run it.

## Suggested order of work

1. **Interaction backend first.** Smallest, best-contained change — one new
   worker script behind an unchanged interface — and it removes a licence
   requirement from a stage that runs on every pose.
2. **Docking backend second.** Larger, but the existing independent
   interaction check means the gate logic survives unchanged. Needs the
   score-threshold calibration helper.
3. **Ligand preparation last.** Most behavioural divergence from the published
   results, and the least self-contained.

A fully open-source run will not reproduce the paper's numbers, and should not
claim to. It should reproduce the *method*: hard gates, a cumulative archive of
successes, and fine-tuning on the whole archive.
