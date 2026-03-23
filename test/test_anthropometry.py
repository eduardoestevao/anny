import unittest
import torch
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import anny
from anny.anthropometry import Anthropometry


class TestAnthropometry(unittest.TestCase):
    model = None
    anthro = None

    @classmethod
    def setUpClass(cls):
        measure_labels = [l for l in anny.create_fullbody_model(local_changes=True).local_change_labels
                          if l.startswith('measure-')]
        cls.model = anny.create_fullbody_model(local_changes=measure_labels)
        cls.anthro = Anthropometry(cls.model)
        # Precompute default output
        with torch.no_grad():
            cls.default_output = cls.model(
                phenotype_kwargs={k: torch.tensor([0.5]) for k in cls.model.phenotype_labels}
            )

    def _get_output(self, **phenotype_overrides):
        pk = {k: torch.tensor([0.5]) for k in self.model.phenotype_labels}
        for k, v in phenotype_overrides.items():
            pk[k] = torch.tensor([v])
        with torch.no_grad():
            return self.model(phenotype_kwargs=pk)

    def test_all_circumferences_positive(self):
        rv = self.default_output['rest_vertices']
        circ_methods = [
            'chest_circumference', 'waist_circumference', 'hip_circumference',
            'neck_circumference', 'head_circumference', 'thigh_circumference',
            'calf_circumference', 'bicep_circumference', 'forearm_circumference',
            'wrist_circumference', 'ankle_circumference',
        ]
        for name in circ_methods:
            val = getattr(self.anthro, name)(rv).item()
            self.assertGreater(val, 0.0, f"{name} should be positive, got {val}")

    def test_all_lengths_positive(self):
        rbh = self.default_output['rest_bone_heads']
        for name in ['arm_length', 'leg_length', 'shoulder_breadth', 'shoulder_to_crotch']:
            val = getattr(self.anthro, name)(rbh).item()
            self.assertGreater(val, 0.0, f"{name} should be positive, got {val}")

    def test_reasonable_ranges(self):
        """Verify measurements are in anatomically plausible ranges (in meters)."""
        rv = self.default_output['rest_vertices']
        rbh = self.default_output['rest_bone_heads']
        m = self.anthro(rv, rbh)

        ranges = {
            'height': (1.0, 2.2),
            'chest_circumference': (0.6, 1.3),
            'waist_circumference': (0.5, 1.2),
            'hip_circumference': (0.7, 1.3),
            'neck_circumference': (0.25, 0.50),
            'head_circumference': (0.45, 0.65),
            'thigh_circumference': (0.35, 0.75),
            'calf_circumference': (0.25, 0.50),
            'bicep_circumference': (0.18, 0.45),
            'forearm_circumference': (0.15, 0.35),
            'wrist_circumference': (0.12, 0.22),
            'ankle_circumference': (0.18, 0.35),
            'arm_length': (0.40, 0.75),
            'leg_length': (0.55, 1.10),
            'shoulder_breadth': (0.15, 0.30),
            'shoulder_to_crotch': (0.35, 0.70),
        }
        for name, (lo, hi) in ranges.items():
            if name in m:
                val = m[name].item()
                self.assertGreater(val, lo, f"{name}={val:.4f} below minimum {lo}")
                self.assertLess(val, hi, f"{name}={val:.4f} above maximum {hi}")

    def test_height_monotonic(self):
        """Height should increase with height parameter."""
        heights = []
        for h in [0.1, 0.5, 0.9]:
            out = self._get_output(height=h)
            heights.append(self.anthro.height(out['rest_vertices']).item())
        self.assertLess(heights[0], heights[1])
        self.assertLess(heights[1], heights[2])

    def test_waist_increases_with_weight(self):
        """Waist circumference should increase with weight parameter."""
        waists = []
        for w in [0.1, 0.9]:
            out = self._get_output(weight=w)
            waists.append(self.anthro.waist_circumference(out['rest_vertices']).item())
        self.assertLess(waists[0], waists[1])

    def test_batch_consistency(self):
        """Batched computation should match individual computation."""
        batch_size = 4
        pk = {k: torch.rand(batch_size) for k in self.model.phenotype_labels}
        with torch.no_grad():
            out = self.model(phenotype_kwargs=pk)
        rv = out['rest_vertices']
        rbh = out['rest_bone_heads']

        m_batch = self.anthro(rv, rbh)

        for i in range(batch_size):
            rv_i = rv[i:i+1]
            rbh_i = rbh[i:i+1]
            m_i = self.anthro(rv_i, rbh_i)

            for name in m_batch:
                torch.testing.assert_close(
                    m_batch[name][i:i+1], m_i[name],
                    atol=1e-6, rtol=1e-6,
                    msg=f"Batch mismatch for {name} at index {i}"
                )

    def test_bilateral_symmetry(self):
        """For gender=0.5, left and right circumferences should be equal."""
        rv = self.default_output['rest_vertices']
        for name in ['thigh', 'calf', 'bicep', 'forearm', 'wrist', 'ankle']:
            left = self.anthro._circumference(
                rv, self.anthro._circumference_loops[f'{name}_l']).item()
            right = self.anthro._circumference(
                rv, self.anthro._circumference_loops[f'{name}_r']).item()
            self.assertAlmostEqual(left, right, places=4,
                                   msg=f"{name} L={left:.4f} != R={right:.4f}")

    def test_call_returns_all_keys(self):
        """__call__ should return all measurement keys."""
        rv = self.default_output['rest_vertices']
        rbh = self.default_output['rest_bone_heads']
        m = self.anthro(rv, rbh)

        expected_keys = {
            'height', 'waist_circumference', 'volume', 'mass', 'bmi',
            'chest_circumference', 'hip_circumference', 'neck_circumference',
            'head_circumference', 'thigh_circumference', 'calf_circumference',
            'bicep_circumference', 'forearm_circumference', 'wrist_circumference',
            'ankle_circumference', 'arm_length', 'leg_length',
            'shoulder_breadth', 'shoulder_to_crotch',
        }
        self.assertEqual(set(m.keys()), expected_keys)

    def test_local_change_sensitivity(self):
        """Bust local change should increase chest circumference."""
        pk = {k: torch.tensor([0.5]) for k in self.model.phenotype_labels}
        lc_zero = {k: torch.tensor([0.0]) for k in self.model.local_change_labels}
        lc_incr = dict(lc_zero)

        bust_label = 'measure-bust-circ-incr'
        if bust_label in lc_incr:
            lc_incr[bust_label] = torch.tensor([1.0])

            with torch.no_grad():
                out_base = self.model(phenotype_kwargs=pk, local_changes_kwargs=lc_zero)
                out_incr = self.model(phenotype_kwargs=pk, local_changes_kwargs=lc_incr)

            chest_base = self.anthro.chest_circumference(out_base['rest_vertices']).item()
            chest_incr = self.anthro.chest_circumference(out_incr['rest_vertices']).item()
            self.assertGreater(chest_incr, chest_base,
                               f"Chest should increase with bust local change: {chest_base:.4f} -> {chest_incr:.4f}")


if __name__ == '__main__':
    unittest.main()
