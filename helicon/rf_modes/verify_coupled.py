"""Unrelaxed verification and continued coupling with process-parallel RF modes.

Run with python3 -m helicon.rf_modes.verify_coupled --help.
Only RF modes run concurrently; the pool closes before transport starts.
"""
import os

# Set before NumPy/SciPy import, including in spawned workers.
for _key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_key] = '1'

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np

from .. import spatial
from ..records import read_json, write_json, digest, utc_now
from ..spatial_seed import interpolate
from ..rf.materials import cold_epsilon
from ..rf.spatial_maps import PlasmaMap
from .nagoya import setup, power_checks, differences
from .meridian import solve_mode


def transfer(watts, source_r, source_z, target_r, target_z):
    """Transfer integrated annular cell watts by physical overlap, no rescaling."""
    def overlap(target, source):
        return np.maximum(0., np.minimum(target[1:, None], source[None, 1:])
                          - np.maximum(target[:-1, None], source[None, :-1])) / np.diff(source)[None, :]
    result = overlap(target_z, source_z) @ watts @ overlap(target_r**2, source_r**2).T
    np.testing.assert_allclose(result.sum(), watts.sum(), rtol=1e-10, atol=1e-14)
    return result


def field_change(new, old, volumes):
    return float(np.sqrt(np.sum(volumes*(new-old)**2)/np.sum(volumes*old**2)))


_worker_data = None


def _initialize(material_path, case, r, nz, sheet):
    global _worker_data
    # Each worker reads the tensor once, rather than receiving it for every mode.
    eps = np.load(material_path, mmap_mode='r', allow_pickle=False)
    _worker_data = case, r, nz, sheet, eps


def _mode(m):
    case, r, nz, sheet, eps = _worker_data
    start = time.perf_counter()
    fields, stats = solve_mode(case, eps, m, 0., len(r)-1, nz,
                               radial_edges=r, sheet=sheet)
    watts = fields['cell_absorbed_W']
    passed = power_checks(stats, watts)
    stats.update(m=m, seconds=time.perf_counter()-start, passed=passed)
    if not passed:
        raise ArithmeticError(f'RF checks failed: m={m}, diagnostics={stats}')
    # Do not send large electric/magnetic field arrays back to the controller.
    return watts, stats


def modal_sum(material_path, case, r, nz, sheet, max_m, workers, out):
    modes = [m for high in range(1, max_m+1, 2) for m in (high, -high)]
    kwargs = (str(material_path), case, r, nz, sheet)
    total = np.zeros((nz, len(r)-1))
    before_last = None
    checks = []
    start = time.perf_counter()
    def consume(iterator):
        nonlocal before_last
        for i, (watts, stats) in enumerate(iterator):
            total[:] += watts
            checks.append(stats)
            write_json(out/'rf_checks.json', checks)
            print(f"  mode {stats['m']:+d} passed ({stats['seconds']:.1f} s)", flush=True)
            if i == len(modes)-3:
                before_last = total.copy()
    if workers == 1:
        _initialize(*kwargs)
        consume(map(_mode, modes))
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn'),
                                 initializer=_initialize, initargs=kwargs) as pool:
            consume(pool.map(_mode, modes))
    return total, before_last, time.perf_counter()-start


def run(args):
    source = args.state.resolve()
    previous = read_json(source/'spatial_summary.json')
    if previous['status'] != 'converged':
        raise ValueError('Starting transport state must be converged')
    base_config = previous['input']
    spatial.validate(base_config)
    geometry = spatial.load_geometry(args.geometry)
    base_grid = spatial.Grid(geometry, base_config['nr'], base_config['nz'])
    with np.load(source/'plasma_fields.npz', allow_pickle=False) as data:
        initial = {k: data[k].copy() for k in data.files}
    for key, faces in [('r_faces_m', base_grid.rf), ('z_faces_m', base_grid.zf)]:
        np.testing.assert_allclose(initial[key], faces, rtol=0, atol=1e-12)
    np.testing.assert_allclose(initial['cell_volume_m3'], base_grid.volumes, rtol=1e-12)
    settings = read_json(args.rf_settings/'run.json')
    c = settings['rf_inputs']
    for key, expected in [('radius_m', geometry['chamber']['radius']),
                          ('length_m', geometry['chamber']['length']),
                          ('z_start_m', geometry['chamber']['z_start'])]:
        np.testing.assert_allclose(c['chamber'][key], expected, rtol=0, atol=1e-12)
    config = dict(base_config, nr=args.nr or base_config['nr'], nz=args.nz or base_config['nz'])
    spatial.validate(config)
    grid = spatial.Grid(geometry, config['nr'], config['nz'])
    if grid.shape != base_grid.shape:
        old_q = transfer(initial['q_abs_W_m3']*base_grid.volumes,
                         base_grid.rf, base_grid.zf, grid.rf, grid.zf)/grid.volumes
        initial = interpolate(initial, base_grid, grid, config)
        initial['q_abs_W_m3'] = old_q
    power = config['absorbed_power_W']
    np.testing.assert_allclose(np.sum(initial['q_abs_W_m3']*grid.volumes), power, rtol=1e-10)
    counts = [n*args.rf_scale for n in settings['radial_cells']]
    rf_nz = settings['nz']*args.rf_scale
    case, r, radial_eps, sheet = setup(c, counts, settings['outer_radius_m'],
                                      settings['current_peak_A'], uniform_plasma=False)
    z = np.linspace(case['z_start_m'], case['z_start_m']+case['length_m'], rf_nz+1)
    zz, rr = np.meshgrid((z[:-1]+z[1:])/2, (r[:counts[0]]+r[1:counts[0]+1])/2, indexing='ij')
    xyz = np.column_stack((rr.ravel(), np.zeros(rr.size), zz.ravel()))
    args.out.mkdir(parents=True, exist_ok=False)
    record = dict(status='running', started_utc=utc_now(), source_state=str(source),
                  source_fields_sha256=digest(source/'plasma_fields.npz'),
                  source_summary_sha256=digest(source/'spatial_summary.json'),
                  rf_settings=str(args.rf_settings.resolve()),
                  rf_settings_sha256=digest(args.rf_settings/'run.json'),
                  radial_cells=counts, rf_nz=rf_nz, workers=args.workers,
                  max_m=args.max_m, relaxation=args.relaxation,
                  tolerance=args.tolerance, consecutive=args.consecutive,
                  source_hashes={str(p.relative_to(Path(__file__).parents[2])):digest(p)
                                 for p in Path(__file__).parents[1].rglob('*.py')},
                  history=[])
    write_json(args.out/'geometry.json', geometry)
    write_json(args.out/'plasma_config.json', config)
    write_json(args.out/'rf_settings.json', settings)
    write_json(args.out/'run.json', record)
    streak = 0
    try:
        if grid.shape != base_grid.shape:
            # Validate an interpolated seed by solving on the target grid first.
            previous, initial = spatial.solve(geometry, config, initial['q_abs_W_m3'],
                                               initial=initial, solver='sparse_newton')
            spatial.save(args.out/'grid_seed', previous, initial)
            if previous['status'] != 'converged':
                raise ArithmeticError('Target-grid seed solve failed')
        for iteration in range(1, args.iterations+1):
            step = args.out/f'iteration-{iteration:03d}'
            step.mkdir()
            spatial.save(step/'input_state', previous, initial)
            state = PlasmaMap(step/'input_state/plasma_fields.npz')(xyz)
            eps = np.broadcast_to(radial_eps, (rf_nz, *radial_eps.shape)).copy()
            eps[:, :counts[0]] = cold_epsilon(c['frequency_Hz'], state['electron_density_m3'],
                state['collision_frequency_s'], config['uniform_B_T']).reshape(rf_nz, counts[0], 3, 3)
            material = step/'epsilon.npy'
            np.save(material, eps)
            del eps
            print(f'Iteration {iteration}: {args.workers} RF workers', flush=True)
            total, lower, seconds = modal_sum(material, case, r, rf_nz, sheet,
                                               args.max_m, args.workers, step)
            watts = total[:, :counts[0]]
            cutoff = differences(lower[:, :counts[0]], watts)
            write_json(step/'cutoff.json', cutoff)
            if max(cutoff.values()) >= args.cutoff_tolerance:
                raise ArithmeticError('Modal cutoff sensitivity exceeds tolerance; increase --max-m')
            vol = np.pi*np.diff(z)[:, None]*np.diff(r[:counts[0]+1]**2)
            np.savez_compressed(step/'heating_rz.npz', r_faces_m=r[:counts[0]+1], z_faces_m=z,
                                cell_absorbed_W=watts, cell_volume_m3=vol, q_abs_W_m3=watts/vol)
            raw_q = transfer(watts, r[:counts[0]+1], z, grid.rf, grid.zf)/watts.sum()*power/grid.volumes
            old_q = initial['q_abs_W_m3']
            heating_error = float(np.sum(abs(raw_q-old_q)*grid.volumes)/power)
            q = (1-args.relaxation)*old_q+args.relaxation*raw_q
            print('RF complete; solving transport (RF workers have exited)', flush=True)
            summary, fields = spatial.solve(geometry, config, q, initial=initial, solver='sparse_newton')
            spatial.save(step/'solution', summary, fields)
            if summary['status'] != 'converged':
                raise ArithmeticError('Transport checks failed')
            old_exit = previous['balances']['exit_ions_s']
            new_exit = summary['balances']['exit_ions_s']
            errors = dict(unrelaxed_heating_L1=heating_error,
                          density_relative_L2=field_change(fields['electron_density_m3'], initial['electron_density_m3'], grid.volumes),
                          Te_relative_L2=field_change(fields['electron_temperature_eV'], initial['electron_temperature_eV'], grid.volumes),
                          exit_relative=abs(new_exit/old_exit-1))
            streak = streak+1 if max(errors.values()) < args.tolerance else 0
            row = dict(iteration=iteration, errors=errors, exit_ions_s=new_exit,
                       signed_exit_change_percent=100*(new_exit/old_exit-1),
                       RF_plasma_power_W=float(watts.sum()), RF_wall_seconds=seconds,
                       balances=summary['balances'], consecutive_below_tolerance=streak,
                       solution=str((step/'solution').resolve()))
            write_json(step/'metrics.json', row)
            record['history'].append(row)
            write_json(args.out/'run.json', record)
            print(row, flush=True)
            initial, previous = fields, summary
            if streak >= args.consecutive:
                record['status'] = 'coupling_criteria_met'
                break
        else:
            record['status'] = 'verification_completed' if args.iterations == 1 else 'iteration_limit'
    except BaseException as exc:
        record.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        record['finished_utc'] = utc_now()
        write_json(args.out/'run.json', record)
    print(f"{record['status']}: {args.out/'run.json'}", flush=True)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--state', type=Path, required=True, help='Accepted solution directory')
    p.add_argument('--geometry', type=Path, required=True)
    p.add_argument('--rf-settings', type=Path, required=True, help='Nagoya run with run.json')
    p.add_argument('--out', type=Path, required=True, help='Fresh output directory')
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--max-m', type=int, default=11)
    p.add_argument('--rf-scale', type=int, default=1, help='Multiply all RF mesh counts')
    p.add_argument('--nr', type=int, help='Target transport radial cells')
    p.add_argument('--nz', type=int, help='Target transport axial cells')
    p.add_argument('--iterations', type=int, default=1)
    p.add_argument('--relaxation', type=float, default=1.)
    p.add_argument('--tolerance', type=float, default=.01)
    p.add_argument('--cutoff-tolerance', type=float, default=.01)
    p.add_argument('--consecutive', type=int, default=3)
    args = p.parse_args()
    if (min(args.workers, args.rf_scale, args.iterations, args.consecutive) < 1
            or args.max_m < 3 or args.max_m % 2 != 1
            or not 0 < args.relaxation <= 1 or not 0 < args.tolerance < 1
            or not 0 < args.cutoff_tolerance < 1
            or (args.nr is not None and args.nr < 2) or (args.nz is not None and args.nz < 2)):
        p.error('Invalid workers, grid counts, modes, relaxation or tolerances')
    run(args)


if __name__ == '__main__':
    main()
