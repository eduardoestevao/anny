# Anny
# Copyright (C) 2025 NAVER Corp.
# Apache License, Version 2.0

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch

from anny.anthropometry import Anthropometry


# Mapping from real-world age (years) to Anny age parameter [0, 1].
# Anny anchors: newborn=-1/3, baby=0, child=1/3, young=2/3, old=1
# Approximate: 0y→-0.33, 2y→0, 8y→0.33, 25y→0.67, 80y→1.0
_AGE_YEARS = torch.tensor([0.0, 2.0, 8.0, 25.0, 80.0])
_AGE_ANNY  = torch.tensor([-1/3, 0.0, 1/3, 2/3, 1.0])


def age_years_to_anny(age_years: torch.Tensor) -> torch.Tensor:
    """Convert real-world age in years to Anny age parameter.

    Uses piecewise linear interpolation between known anchor points.
    Clamps to valid range.
    """
    age_years = torch.clamp(age_years.float(), 0.0, 90.0)
    idx = torch.searchsorted(_AGE_YEARS, age_years).clamp(1, len(_AGE_YEARS) - 1)
    lo_y, hi_y = _AGE_YEARS[idx - 1], _AGE_YEARS[idx]
    lo_a, hi_a = _AGE_ANNY[idx - 1], _AGE_ANNY[idx]
    alpha = (age_years - lo_y) / (hi_y - lo_y)
    anny_age = lo_a + alpha * (hi_a - lo_a)
    # Map to [0, 1] range expected by phenotype system
    # Anny internally uses anchors starting at -1/3, but the user-facing param is [0, 1]
    # linspace(-1/3, 1, 5) maps to user values linspace(0, 1, 5) = [0, 0.25, 0.5, 0.75, 1.0]
    # So anny_val=-1/3 → user=0, anny_val=0 → user=0.25, anny_val=1/3 → user=0.5, etc.
    user_age = (anny_age + 1/3) / (1 + 1/3)  # map [-1/3, 1] → [0, 1]
    return user_age.clamp(0.0, 1.0)


@dataclass
class FitReport:
    """Validation report for a measurement fitting result."""

    target: Dict[str, torch.Tensor]
    fitted: Dict[str, torch.Tensor]
    errors_m: Dict[str, torch.Tensor] = field(init=False)
    errors_cm: Dict[str, torch.Tensor] = field(init=False)
    errors_pct: Dict[str, torch.Tensor] = field(init=False)
    mean_abs_error_cm: float = field(init=False)
    max_abs_error_cm: float = field(init=False)
    quality: str = field(init=False)  # 'excellent', 'good', 'fair', 'poor'
    warnings: List[str] = field(init=False)

    def __post_init__(self):
        self.errors_m = {}
        self.errors_cm = {}
        self.errors_pct = {}
        self.warnings = []

        all_abs_errors_cm = []
        for name in self.target:
            t = self.target[name]
            f = self.fitted[name]
            err = (f - t).abs()
            self.errors_m[name] = err
            self.errors_cm[name] = err * 100
            # Percentage error (avoid div by zero)
            self.errors_pct[name] = torch.where(
                t.abs() > 1e-6, err / t.abs() * 100, torch.zeros_like(err)
            )
            all_abs_errors_cm.append(self.errors_cm[name])

            # Flag problematic measurements (>3cm or >5%)
            max_err_cm = self.errors_cm[name].max().item()
            max_err_pct = self.errors_pct[name].max().item()
            if max_err_cm > 3.0:
                self.warnings.append(f"{name}: max error {max_err_cm:.1f}cm ({max_err_pct:.1f}%)")

        all_errors = torch.cat(all_abs_errors_cm)
        self.mean_abs_error_cm = all_errors.mean().item()
        self.max_abs_error_cm = all_errors.max().item()

        if self.max_abs_error_cm < 1.0:
            self.quality = 'excellent'
        elif self.max_abs_error_cm < 3.0:
            self.quality = 'good'
        elif self.max_abs_error_cm < 5.0:
            self.quality = 'fair'
        else:
            self.quality = 'poor'

    def summary(self) -> str:
        lines = [f"Fit quality: {self.quality} (mean={self.mean_abs_error_cm:.2f}cm, max={self.max_abs_error_cm:.2f}cm)"]
        for name in self.target:
            t_cm = self.target[name].mean().item() * 100
            f_cm = self.fitted[name].mean().item() * 100
            e_cm = self.errors_cm[name].mean().item()
            e_pct = self.errors_pct[name].mean().item()
            flag = " !!!" if e_cm > 3.0 else ""
            lines.append(f"  {name:25s}: target={t_cm:6.1f}cm  fitted={f_cm:6.1f}cm  err={e_cm:5.2f}cm ({e_pct:4.1f}%){flag}")
        if self.warnings:
            lines.append("Warnings:")
            for w in self.warnings:
                lines.append(f"  - {w}")
        return "\n".join(lines)


class MeasurementRegressor:
    """Estimate Anny phenotype + local_changes parameters to match target body measurements.

    Uses a two-stage optimization:
      1. Coarse: optimize phenotype parameters (gender, weight, height, muscle, etc.)
      2. Fine: optimize measure-* local_changes for per-measurement tuning

    Both stages use finite-difference Jacobians and least-squares updates.

    Supports additional constraints:
      - weight_kg: target body weight in kg (uses Anthropometry.mass)
      - age_years: real-world age in years (mapped to Anny age parameter)
      - gender: 0.0=male, 1.0=female (set as fixed phenotype)
    """

    # Circumference measurements (computed from rest_vertices)
    CIRCUMFERENCE_NAMES = [
        'chest_circumference', 'waist_circumference', 'hip_circumference',
        'neck_circumference', 'head_circumference', 'thigh_circumference',
        'calf_circumference', 'bicep_circumference', 'forearm_circumference',
        'wrist_circumference', 'ankle_circumference',
    ]

    # Length measurements (computed from rest_bone_heads)
    LENGTH_NAMES = [
        'arm_length', 'leg_length', 'shoulder_breadth', 'shoulder_to_crotch',
    ]

    def __init__(
        self,
        model,
        anthropometry: Anthropometry,
        eps: float = 0.05,
        max_n_iters_phenotype: int = 10,
        max_n_iters_local: int = 10,
        measurement_weights: Optional[Dict[str, float]] = None,
        verbose: bool = False,
    ):
        self.model = model
        self.anthropometry = anthropometry
        self.eps = eps
        self.max_n_iters_phenotype = max_n_iters_phenotype
        self.max_n_iters_local = max_n_iters_local
        self.verbose = verbose
        self.dtype = model.dtype
        self.device = model.device

        self.measurement_weights = measurement_weights or {}

        # Identify which local_change_labels are measure-* (optimizable)
        self.measure_local_labels = [
            l for l in model.local_change_labels if l.startswith('measure-')
        ]

    def _compute_measurements(
        self,
        phenotype_kwargs: Dict[str, torch.Tensor],
        local_changes_kwargs: Dict[str, torch.Tensor],
        measurement_names: List[str],
    ) -> torch.Tensor:
        """Forward pass + measurement extraction.

        Returns: [B, M] tensor of measurement values.
        """
        output = self.model(
            phenotype_kwargs=phenotype_kwargs,
            local_changes_kwargs=local_changes_kwargs,
        )
        rest_vertices = output['rest_vertices']
        rest_bone_heads = output['rest_bone_heads']

        values = []
        for name in measurement_names:
            if name == 'height':
                values.append(self.anthropometry.height(rest_vertices))
            elif name == 'mass':
                values.append(self.anthropometry.mass(rest_vertices))
            elif name in self.LENGTH_NAMES:
                fn = getattr(self.anthropometry, name)
                values.append(fn(rest_bone_heads))
            else:
                fn = getattr(self.anthropometry, name)
                values.append(fn(rest_vertices))

        return torch.stack(values, dim=-1)  # [B, M]

    def _compute_jacobian_batched(
        self,
        phenotype_kwargs: Dict[str, torch.Tensor],
        local_changes_kwargs: Dict[str, torch.Tensor],
        param_keys: List[str],
        param_source: str,  # 'phenotype' or 'local_changes'
        measurement_names: List[str],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute measurement Jacobian via batched finite differences.

        Stacks B*(D+1) samples in a single forward pass for efficiency.

        Returns:
            M_base: [B, M] base measurements
            J: [B, M, D] Jacobian matrix
        """
        batch_size = next(iter(phenotype_kwargs.values())).shape[0]
        D = len(param_keys)
        n_copies = D + 1  # 1 baseline + D perturbed

        # Replicate all params: [B] -> [B*(D+1)]
        pk_all = {
            k: v.unsqueeze(1).repeat(1, n_copies).flatten(0, 1)
            for k, v in phenotype_kwargs.items()
        }
        lc_all = {
            k: v.unsqueeze(1).repeat(1, n_copies).flatten(0, 1)
            for k, v in local_changes_kwargs.items()
        }

        # Perturb each parameter in its corresponding slot
        source = pk_all if param_source == 'phenotype' else lc_all
        for i, key in enumerate(param_keys):
            # Indices for the (i+1)-th copy across all batch elements
            indices = [i + 1 + j * n_copies for j in range(batch_size)]
            source[key][indices] += self.eps

        # Single forward pass
        M_all = self._compute_measurements(pk_all, lc_all, measurement_names)
        # [B*(D+1), M] -> [B, D+1, M]
        M_all = M_all.reshape(batch_size, n_copies, -1)

        M_base = M_all[:, 0, :]  # [B, M]
        M_perturbed = M_all[:, 1:, :]  # [B, D, M]

        J = (M_perturbed - M_base.unsqueeze(1)) / self.eps  # [B, D, M]
        J = J.permute(0, 2, 1)  # [B, M, D]

        return M_base, J

    @torch.no_grad()
    def __call__(
        self,
        target_measurements: Dict[str, torch.Tensor],
        initial_phenotype_kwargs: Optional[Dict[str, float]] = None,
        excluded_phenotypes: Optional[List[str]] = None,
        max_delta_phenotype: float = 0.15,
        max_delta_local: float = 0.3,
        optimize_local_changes: bool = True,
        weight_kg: Optional[torch.Tensor] = None,
        age_years: Optional[torch.Tensor] = None,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, torch.Tensor], FitReport]:
        """Fit phenotype + local_changes to match target measurements.

        Args:
            target_measurements: Dict of measurement_name -> [B] tensor (in meters).
            initial_phenotype_kwargs: Known fixed values (e.g., {'gender': 0.0}).
            excluded_phenotypes: Phenotype params to freeze from optimization.
            max_delta_phenotype: Max update per iteration for phenotype params.
            max_delta_local: Max update per iteration for local_changes.
            optimize_local_changes: Whether to run stage 2 (local_changes).
            weight_kg: Optional [B] body weight in kg. Added as 'mass' constraint.
            age_years: Optional [B] age in years. Mapped to Anny age and fixed.

        Returns:
            phenotype_kwargs: Dict of fitted phenotype parameters.
            local_changes_kwargs: Dict of fitted local change parameters.
            final_measurements: Dict of achieved measurement values.
            report: FitReport with per-measurement errors and quality assessment.
        """
        initial_phenotype_kwargs = dict(initial_phenotype_kwargs or {})
        excluded_phenotypes = list(excluded_phenotypes or [])

        # Handle age: map to Anny parameter and fix it
        if age_years is not None:
            anny_age = age_years_to_anny(age_years)
            initial_phenotype_kwargs['age'] = anny_age
            if 'age' not in excluded_phenotypes:
                excluded_phenotypes.append('age')

        # Handle weight: add mass as a measurement target
        # Anny computes mass = volume * 980 kg/m³
        augmented_targets = dict(target_measurements)
        if weight_kg is not None:
            augmented_targets['mass'] = weight_kg.to(dtype=torch.float32)
            # Mass has different scale (~60kg vs ~0.8m), weight it to normalize
            if 'mass' not in self.measurement_weights:
                self.measurement_weights['mass'] = 0.02  # ~1/50 to normalize scale

        measurement_names = list(augmented_targets.keys())
        batch_size = next(iter(augmented_targets.values())).shape[0]

        # Target vector [B, M]
        M_target = torch.stack(
            [augmented_targets[n] for n in measurement_names], dim=-1
        ).to(dtype=self.dtype, device=self.device)

        # Measurement weight diagonal
        w = torch.tensor(
            [self.measurement_weights.get(n, 1.0) for n in measurement_names],
            dtype=self.dtype, device=self.device,
        )

        # Initialize phenotype params
        phenotype_kwargs = {
            k: torch.full((batch_size,), 0.5, dtype=self.dtype, device=self.device)
            for k in self.model.phenotype_labels
        }
        for k, v in initial_phenotype_kwargs.items():
            if k in phenotype_kwargs:
                if isinstance(v, torch.Tensor):
                    phenotype_kwargs[k] = v.to(dtype=self.dtype, device=self.device)
                else:
                    phenotype_kwargs[k] = torch.full(
                        (batch_size,), float(v), dtype=self.dtype, device=self.device
                    )

        # Initialize local changes to zero
        local_changes_kwargs = {
            k: torch.zeros(batch_size, dtype=self.dtype, device=self.device)
            for k in self.model.local_change_labels
        }

        # Phenotype keys to optimize
        optim_phenotype_keys = [
            k for k in self.model.phenotype_labels if k not in excluded_phenotypes
        ]

        convergence_threshold = 1e-4  # 0.1mm mean abs error

        # ===== Stage 1: Phenotype optimization =====
        if optim_phenotype_keys:
            for it in range(self.max_n_iters_phenotype):
                M_base, J = self._compute_jacobian_batched(
                    phenotype_kwargs, local_changes_kwargs,
                    optim_phenotype_keys, 'phenotype', measurement_names,
                )

                residual = M_target - M_base  # [B, M]
                mean_err = torch.abs(residual).mean().item()

                if self.verbose:
                    print(f"  Phenotype iter {it}: mean abs error = {mean_err*100:.2f} cm")

                if mean_err < convergence_threshold:
                    break

                # Weighted least squares: W * J * delta = W * residual
                J_w = J * w.unsqueeze(0).unsqueeze(-1)
                r_w = residual * w.unsqueeze(0)

                delta = torch.linalg.lstsq(J_w, r_w).solution
                delta = torch.nan_to_num(delta, nan=0.0)
                delta = torch.clamp(delta, -max_delta_phenotype, max_delta_phenotype)

                for i, k in enumerate(optim_phenotype_keys):
                    phenotype_kwargs[k] = torch.clamp(
                        phenotype_kwargs[k] + delta[:, i], 0.01, 0.99
                    )

        # ===== Stage 2: Local changes optimization =====
        optim_local_keys = self.measure_local_labels if optimize_local_changes else []

        if optim_local_keys:
            M_check = self._compute_measurements(
                phenotype_kwargs, local_changes_kwargs, measurement_names,
            )
            pre_err = torch.abs(M_target - M_check).mean().item()

            if pre_err > convergence_threshold:
                best_err = pre_err
                best_lc = {k: v.clone() for k, v in local_changes_kwargs.items()}

                for it in range(self.max_n_iters_local):
                    M_base, J = self._compute_jacobian_batched(
                        phenotype_kwargs, local_changes_kwargs,
                        optim_local_keys, 'local_changes', measurement_names,
                    )

                    residual = M_target - M_base
                    mean_err = torch.abs(residual).mean().item()

                    if self.verbose:
                        print(f"  Local iter {it}: mean abs error = {mean_err*100:.2f} cm")

                    if mean_err < best_err:
                        best_err = mean_err
                        best_lc = {k: v.clone() for k, v in local_changes_kwargs.items()}

                    if mean_err < convergence_threshold:
                        break

                    J_w = J * w.unsqueeze(0).unsqueeze(-1)
                    r_w = residual * w.unsqueeze(0)

                    delta = torch.linalg.lstsq(J_w, r_w).solution
                    delta = torch.nan_to_num(delta, nan=0.0)
                    delta = torch.clamp(delta, -max_delta_local, max_delta_local)

                    for i, k in enumerate(optim_local_keys):
                        local_changes_kwargs[k] = torch.clamp(
                            local_changes_kwargs[k] + delta[:, i], -2.0, 2.0
                        )

                # Restore best local changes if final state is worse
                M_final_check = self._compute_measurements(
                    phenotype_kwargs, local_changes_kwargs, measurement_names,
                )
                final_err = torch.abs(M_target - M_final_check).mean().item()
                if final_err > best_err:
                    local_changes_kwargs = best_lc

        # Final measurements (only the original targets, not augmented)
        original_names = list(target_measurements.keys())
        M_final = self._compute_measurements(
            phenotype_kwargs, local_changes_kwargs, original_names
        )
        final_measurements = {
            name: M_final[:, i] for i, name in enumerate(original_names)
        }

        # Validation report
        report = FitReport(
            target={k: v.to(self.dtype) for k, v in target_measurements.items()},
            fitted=final_measurements,
        )

        if self.verbose:
            print()
            print(report.summary())

        return phenotype_kwargs, local_changes_kwargs, final_measurements, report
