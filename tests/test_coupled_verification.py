"""Conservative transfer and independent process execution regressions."""
import tempfile
from pathlib import Path
import unittest
import subprocess
import sys

import numpy as np

from helicon.rf.config import load
from helicon.rf_modes.nagoya import setup
from helicon.rf_modes.verify_coupled import transfer, field_change, modal_sum
from helicon import spatial
from helicon.records import write_json, read_json


class CoupledVerification(unittest.TestCase):
    def test_annular_overlap_and_non_nested_axial_grid(self):
        # Constant volumetric heating has an exact answer on any target grid.
        r = np.array([0., .2, 1.])
        z = np.array([-1., -.7, 0.])
        tr = np.array([0., .1, .6, 1.])
        tz = np.linspace(-1., 0., 4)
        watts = 3.*np.pi*np.diff(z)[:, None]*np.diff(r**2)
        expected = 3.*np.pi*np.diff(tz)[:, None]*np.diff(tr**2)
        np.testing.assert_allclose(transfer(watts, r, z, tr, tz), expected, rtol=1e-14)
        with self.assertRaises(AssertionError):
            transfer(watts, r, z, tr, np.array([-.7, 0.]))

    def test_volume_weighted_error(self):
        self.assertAlmostEqual(field_change(np.array([2., 1.]), np.ones(2),
                                           np.array([1., 3.])), .5)

    def test_spawned_modes_match_serial(self):
        c = load()
        case, r, eps, sheet = setup(c, [2, 1, 1, 1], .06, 1.)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            material = root/'eps.npy'
            np.save(material, np.broadcast_to(eps, (4, *eps.shape)))
            for name in ('serial', 'parallel'):
                (root/name).mkdir()
            serial, lower_s, _ = modal_sum(material, case, r, 4, sheet, 3, 1, root/'serial')
            parallel, lower_p, _ = modal_sum(material, case, r, 4, sheet, 3, 2, root/'parallel')
            np.testing.assert_allclose(parallel, serial, rtol=1e-12, atol=1e-18)
            np.testing.assert_allclose(lower_p, lower_s, rtol=1e-12, atol=1e-18)

    def test_complete_unrelaxed_update(self):
        c = spatial.load('config/plasma_spatial_4x4_phelps.json')
        geometry = spatial.load_geometry()
        summary, fields = spatial.solve(geometry, c, solver='sparse_newton')
        self.assertEqual(summary['status'], 'converged')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spatial.save(root/'seed', summary, fields)
            write_json(root/'geometry.json', geometry)
            (root/'rf').mkdir()
            write_json(root/'rf/run.json', dict(rf_inputs=load('config/rf_nagoya.json'),
                radial_cells=[2, 1, 1, 1], nz=4, outer_radius_m=.06, current_peak_A=1.))
            result = subprocess.run([sys.executable, '-m', 'helicon.rf_modes.verify_coupled',
                '--state', str(root/'seed'), '--geometry', str(root/'geometry.json'),
                '--rf-settings', str(root/'rf'), '--out', str(root/'result'),
                '--workers', '2', '--max-m', '3', '--cutoff-tolerance', '.99'],
                capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            record = read_json(root/'result/run.json')
            self.assertEqual(record['status'], 'verification_completed')
            self.assertAlmostEqual(record['history'][0]['balances']['absorbed_power_W'], 100.)
            updated = root/'result/iteration-001/solution'
            with np.load(updated/'plasma_fields.npz') as data, np.load(root/'result/iteration-001/heating_rz.npz') as rf:
                grid = spatial.Grid(geometry, 4, 4)
                transferred = transfer(rf['cell_absorbed_W'], rf['r_faces_m'], rf['z_faces_m'], grid.rf, grid.zf)
                expected = transferred/transferred.sum()*100/grid.volumes
                np.testing.assert_allclose(data['q_abs_W_m3'], expected, rtol=1e-12)


if __name__ == '__main__':
    unittest.main()
