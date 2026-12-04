# Coupled modal RF verification and mesh sensitivity

`python3 -m helicon.rf_modes.verify_coupled` reads an accepted transport
solution (`spatial_summary.json`, `plasma_fields.npz`), geometry, and a Nagoya
run's `run.json` for RF mesh, antenna, enclosure and frequency settings.
It uses the transport configuration's uniform axial B in both models.
It always creates a fresh output directory and never overwrites the source.

The default is one **unrelaxed** update at fixed absorbed power. `--workers 2`
uses two spawned processes for independent signed RF modes, with numerical
library threads limited to one per process. RF workers close before the
serial sparse Newton transport solve begins. Increasing OMP threads alone
does not parallelize these sparse solves. Worker count increases RF memory
use; start with two on the Ryzen 3600 / 32 GB machine and measure before
trying four. No fixed peak memory guarantee is implied.

Example, from the project root on Linux after copying the new Python module:

```bash
state=runs/nagoya-coupling-continue-7y25iv79/uniform/iteration-054/solution
geometry=runs/nagoya-coupling-continue-7y25iv79/geometry.json
rf=runs/nagoya-rf-refined-762qkxpe/uniform

verify() {
  python3 -u -m helicon.rf_modes.verify_coupled \
    --state "$state" --geometry "$geometry" --rf-settings "$rf" \
    --workers 2 "$@"
}

verify --out "runs/coupled-unrelaxed-$(date +%Y%m%d-%H%M%S)"
```

`run.json` contains field changes (volume-weighted relative L2), the signed
exit-flow change, balances, unrelaxed heating L1 mismatch, RF wall time, source
hashes, and the final solution path. `verification_completed` means the one
requested update passed inner checks; it does not mean fixed-point convergence.
`coupling_criteria_met` requires all recorded coupling errors below tolerance
for the requested consecutive count. These numerical criteria do not establish
experimental validity or a bound on remaining discretization error.

After checking that the unrelaxed response is small, compare coupled solutions
on changed meshes. Use a single starting state and change one mesh at a time:

```bash
# Transport sensitivity: reconverge on 64x64, keeping RF unchanged.
verify --nr 64 --nz 64 --iterations 60 --relaxation .3 \
  --tolerance .001 --consecutive 3 \
  --out "runs/coupled-grid64-$(date +%Y%m%d-%H%M%S)"

# Matching, tighter baseline on 128x128 with unchanged RF.
verify --iterations 60 --relaxation .3 --tolerance .001 --consecutive 3 \
  --out "runs/coupled-grid128-$(date +%Y%m%d-%H%M%S)"

# RF sensitivity: double all RF counts, keeping transport at 128x128.
verify --rf-scale 2 --iterations 60 --relaxation .3 \
  --tolerance .001 --consecutive 3 \
  --out "runs/coupled-rf2-$(date +%Y%m%d-%H%M%S)"
```

Run these separately, not concurrently. The factor-two RF refinement can be
much more expensive; assess the first two results before starting it.
`--rf-scale` is relative to `--rf-settings`, not the transport state.
For further transport refinement, `--nr 256 --nz 256` is available, but assess
memory and the 64-to-128 sensitivity first.

On a changed transport grid the tool conservatively transfers the previous
heating, interpolates the initial fields, and first solves that prescribed
heating problem on the target grid. Subsequent iterations recompute material
and RF heating from the updated target-grid state. Thus a converged mesh test
is a coupled test, not just resampling a fixed RF map.

The last signed modal pair is checked against the lower cutoff in each update;
all power and shape changes must be below `--cutoff-tolerance` (default 1%).
Failure stops the run and preserves diagnostics. Raising `--max-m` is the
appropriate follow-up to a cutoff failure. `iteration_limit` is not convergence;
continue using the last saved solution with the matching geometry and RF settings.
Iteration numbering restarts within each new output directory.

To compare mesh results, use exit ion flow and each signed energy-budget term.
For spatial profiles on different grids, transfer integrated particle contents,
energy contents and heating conservatively to common physical bins; do not
compare array entries at differing coordinates. The initial unrelaxed-check
changes are relative to iteration 054; mesh-test iteration changes are relative
to the previous iterate on that mesh and are not the cross-mesh differences.

Verification tests:

```bash
python3 -m unittest discover -s tests -p test_coupled_verification.py -v
```

Tests cover non-nested-grid annular overlap, rejection of lost power,
volume-weighted norms, actual serial versus two-process RF solves, and a small
end-to-end unrelaxed RF-to-transport update. They do not execute the full Linux
128x128 experiment.
