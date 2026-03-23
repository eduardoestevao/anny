import unittest
import torch
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import anny
from anny.anthropometry import Anthropometry
from anny.measurement_regressor import MeasurementRegressor


class TestMeasurementRegressor(unittest.TestCase):
    model = None

    @classmethod
    def setUpClass(cls):
        measure_labels = [
            l for l in anny.create_fullbody_model(local_changes=True).local_change_labels
            if l.startswith('measure-')
        ]
        cls.model = anny.create_fullbody_model(local_changes=measure_labels)
        cls.anthro = Anthropometry(cls.model)
        cls.regressor = MeasurementRegressor(
            cls.model, cls.anthro, eps=0.05,
            max_n_iters_phenotype=10, max_n_iters_local=5,
        )

    def _generate_target(self, **phenotype_overrides):
        """Generate a body with specific phenotype and measure it."""
        pk = {k: torch.tensor([0.5]) for k in self.model.phenotype_labels}
        for k, v in phenotype_overrides.items():
            pk[k] = torch.tensor([v])
        with torch.no_grad():
            out = self.model(phenotype_kwargs=pk)
        measurements = self.anthro(out['rest_vertices'], out['rest_bone_heads'])
        # Remove non-fitting measurements
        for k in ('volume', 'mass', 'bmi'):
            measurements.pop(k, None)
        return measurements, pk

    def test_self_consistency(self):
        """Fit to measurements from a known body; should recover them within 1cm."""
        target_m, target_pk = self._generate_target(
            gender=0.0, height=0.7, weight=0.6, muscle=0.4
        )

        pk_fit, lc_fit, m_fit, report = self.regressor(
            target_measurements=target_m,
            initial_phenotype_kwargs={'gender': 0.0},
            excluded_phenotypes=['gender'],
        )

        for name in target_m:
            target_val = target_m[name].item()
            fitted_val = m_fit[name].item()
            self.assertAlmostEqual(
                target_val, fitted_val, delta=0.01,
                msg=f"{name}: target={target_val:.4f}, fitted={fitted_val:.4f}"
            )

    def test_convergence(self):
        """Error should decrease over iterations."""
        target_m, _ = self._generate_target(gender=1.0, height=0.3, weight=0.7)

        errors = []

        class TrackingRegressor(MeasurementRegressor):
            pass

        # Run with verbose to track errors manually
        pk = {k: torch.tensor([0.5]) for k in self.model.phenotype_labels}
        pk['gender'] = torch.tensor([1.0])
        lc = {k: torch.zeros(1) for k in self.model.local_change_labels}

        M_target = torch.stack(
            [target_m[n] for n in target_m], dim=-1
        )
        names = list(target_m.keys())

        for _ in range(5):
            M_curr = self.regressor._compute_measurements(pk, lc, names)
            err = torch.abs(M_target - M_curr).mean().item()
            errors.append(err)

            # One phenotype optimization step
            M_base, J = self.regressor._compute_jacobian_batched(
                pk, lc,
                [k for k in self.model.phenotype_labels if k != 'gender'],
                'phenotype', names,
            )
            residual = M_target - M_base
            delta = torch.linalg.lstsq(J, residual).solution
            delta = torch.nan_to_num(delta, nan=0.0)
            delta = torch.clamp(delta, -0.15, 0.15)

            optim_keys = [k for k in self.model.phenotype_labels if k != 'gender']
            for i, k in enumerate(optim_keys):
                pk[k] = torch.clamp(pk[k] + delta[:, i], 0.01, 0.99)

        # First error should be larger than last
        self.assertGreater(errors[0], errors[-1])

    def test_batch_mode(self):
        """Batch of 3 different targets should work correctly."""
        # Use more iterations for batch with diverse targets
        regressor = MeasurementRegressor(
            self.model, self.anthro, eps=0.05,
            max_n_iters_phenotype=20, max_n_iters_local=10,
        )

        targets = []
        for gender, height, weight in [(0.0, 0.7, 0.6), (1.0, 0.4, 0.5), (0.0, 0.5, 0.8)]:
            m, _ = self._generate_target(gender=gender, height=height, weight=weight)
            targets.append(m)

        # Stack into batch
        measurement_names = list(targets[0].keys())
        batched_targets = {
            k: torch.cat([t[k] for t in targets]) for k in measurement_names
        }
        initial_gender = torch.tensor([0.0, 1.0, 0.0])

        pk_fit, lc_fit, m_fit, report = regressor(
            target_measurements=batched_targets,
            initial_phenotype_kwargs={'gender': initial_gender},
            excluded_phenotypes=['gender'],
        )

        for name in measurement_names:
            for i in range(3):
                target_val = batched_targets[name][i].item()
                fitted_val = m_fit[name][i].item()
                self.assertAlmostEqual(
                    target_val, fitted_val, delta=0.02,
                    msg=f"Batch[{i}] {name}: target={target_val:.4f}, fitted={fitted_val:.4f}"
                )

    def test_jacobian_shape(self):
        """Jacobian should have correct shape [B, M, D]."""
        pk = {k: torch.tensor([0.5, 0.5]) for k in self.model.phenotype_labels}
        lc = {k: torch.zeros(2) for k in self.model.local_change_labels}
        names = ['height', 'waist_circumference', 'chest_circumference']
        param_keys = ['height', 'weight', 'muscle']

        M_base, J = self.regressor._compute_jacobian_batched(
            pk, lc, param_keys, 'phenotype', names,
        )

        self.assertEqual(M_base.shape, (2, 3))  # [B, M]
        self.assertEqual(J.shape, (2, 3, 3))  # [B, M, D]


    def test_report_quality(self):
        """FitReport should correctly assess quality."""
        target_m, _ = self._generate_target(gender=0.0, height=0.6, weight=0.5)
        pk_fit, lc_fit, m_fit, report = self.regressor(
            target_measurements=target_m,
            initial_phenotype_kwargs={'gender': 0.0},
            excluded_phenotypes=['gender'],
        )
        self.assertEqual(report.quality, 'excellent')
        self.assertLess(report.max_abs_error_cm, 1.0)
        self.assertIsInstance(report.summary(), str)

    def test_weight_kg_constraint(self):
        """Passing weight_kg should improve mass accuracy."""
        target_m, target_pk = self._generate_target(gender=0.0, height=0.6, weight=0.7)

        # Compute target mass
        with torch.no_grad():
            out = self.model(phenotype_kwargs=target_pk)
        target_mass = self.anthro.mass(out['rest_vertices'])  # [1]

        pk_fit, lc_fit, m_fit, report = self.regressor(
            target_measurements=target_m,
            initial_phenotype_kwargs={'gender': 0.0},
            excluded_phenotypes=['gender'],
            weight_kg=target_mass,
        )

        # Fitted mass should be close to target
        with torch.no_grad():
            out_fit = self.model(phenotype_kwargs=pk_fit, local_changes_kwargs=lc_fit)
        fitted_mass = self.anthro.mass(out_fit['rest_vertices']).item()
        target_mass_val = target_mass.item()
        self.assertAlmostEqual(fitted_mass, target_mass_val, delta=2.0,
                               msg=f"Mass: target={target_mass_val:.1f}kg, fitted={fitted_mass:.1f}kg")

    def test_age_years_mapping(self):
        """age_years should map to Anny age parameter and be excluded."""
        from anny.measurement_regressor import age_years_to_anny

        # Test known mappings
        ages = torch.tensor([0.0, 2.0, 8.0, 25.0, 80.0])
        anny_ages = age_years_to_anny(ages)
        self.assertAlmostEqual(anny_ages[0].item(), 0.0, places=2)    # newborn → 0
        self.assertAlmostEqual(anny_ages[1].item(), 0.25, places=2)   # 2y → 0.25
        self.assertAlmostEqual(anny_ages[2].item(), 0.50, places=2)   # 8y → 0.50
        self.assertAlmostEqual(anny_ages[3].item(), 0.75, places=2)   # 25y → 0.75
        self.assertAlmostEqual(anny_ages[4].item(), 1.0, places=2)    # 80y → 1.0

    def test_age_years_passed_to_regressor(self):
        """Passing age_years should fix the age parameter."""
        target_m, _ = self._generate_target(gender=0.0, height=0.6)
        pk_fit, lc_fit, m_fit, report = self.regressor(
            target_measurements=target_m,
            initial_phenotype_kwargs={'gender': 0.0},
            excluded_phenotypes=['gender'],
            age_years=torch.tensor([30.0]),
        )
        # Age should be fixed (mapped from 30 years → ~0.78)
        from anny.measurement_regressor import age_years_to_anny
        expected_age = age_years_to_anny(torch.tensor([30.0])).item()
        self.assertAlmostEqual(pk_fit['age'].item(), expected_age, places=2)


if __name__ == '__main__':
    unittest.main()
