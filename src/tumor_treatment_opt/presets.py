"""Named configurations used in the paper, validation, and tests.

``_PAPER`` holds the full reference parameter set.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import Config

# Reference parameters for the paper results.
_PAPER: dict[str, Any] = dict(
    # Model
    model="3D",
    # Geometry and time discretization
    domain_radius=1.0,
    mesh_max_size=0.1,
    mesh_refinement_radius=0.6, 
    mesh_fine_size=0.05,
    time_order="BDF2",
    final_time=20.0,
    time_step=0.125,
    population_element_order=1,
    displacement_element_order=1,
    lumping=True,
    time_stepping="semi_implicit",
    # Tumor growth and spreading
    growth_rate_sensitive=0.5,
    growth_rate_resistant=0.3,
    turnover_rate=0.05,
    carrying_capacity=1.0,
    diffusion_sensitive=0.01,
    diffusion_resistant=0.01,
    # Reference initial tumor
    initial_peak_occupancy=0.2,
    initial_resistant_fraction=0.05,
    initial_tumor_width=0.2,
    # Treatment schedule and response
    treatment_strength=1.5,
    drug_decay_rate=0.5,
    candidate_times=(0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0, 10.5, 11.0, 11.5, 12.0, 12.5, 13.0, 13.5, 14.0, 14.5, 15.0, 15.5, 16.0, 16.5, 17.0, 17.5, 18.0, 18.5, 19.0, 19.5),
    max_concentration_increment=0.5,
    # Mechanical feedback
    mechanics_enabled=True,
    shear_modulus=1.0,
    poisson_ratio=0.3,
    force_coupling=0.1,
    stress_sensitivity=1.0,
    # Progression, remission, and objective
    progression_multiplier=2.0,
    remission_fraction=0.5,
    remission_window=0.5,
    # Optimization and saved output
    optimization_seed=0,
    optimization_max_iterations=100,
    optimization_population_size=15,
    optimization_tolerance=1.0e-3,
    optimization_polish=False,
    optimization_workers=1,
    field_save_stride=1,
    output_directory=Path("outputs"),
)

# from the Strobl et al. 2021 ranges; mechanics from Weis et al. 2017.
_BREAST: dict[str, Any] = dict(
    model="radial_jax",
    lumping=False,
    time_stepping="semi_implicit",
    time_order="BDF2",
    domain_radius=40.0,
    mesh_max_size=0.05,
    mesh_fine_size=0.05,
    final_time=730.0,
    time_step=0.25,
    candidate_times=tuple(float(t) for t in range(730)),
    growth_rate_sensitive=0.08,
    growth_rate_resistant=0.06,
    turnover_rate=0.02,
    carrying_capacity=1.0,
    diffusion_sensitive=4.2e-3,
    diffusion_resistant=4.2e-3,
    initial_peak_occupancy=0.5,
    initial_resistant_fraction=0.01,
    initial_tumor_width=5.0,
    treatment_strength=1.5,
    drug_decay_rate=0.5,
    max_concentration_increment=0.5,
    mechanics_enabled=True,
    shear_modulus=7500.0,
    poisson_ratio=0.45,
    force_coupling=3930.0, # Pa; Weis et al. 2017 lambda = 2.5e-3 per cell/voxel, times theta_voxel = 1.77e5 cells/mm^3 * 8.9 mm^3 (DW-MRI voxel 1.33x1.33x5 mm) = 1.57e6, since N is normalized here
    stress_sensitivity=2.0e-6,
    remission_window=14.0,
)

# Prostate: alpha_s from Zhang 2017/2022 and Lorenzo 2024 (pilot);
# alpha_r = 0.75 alpha_s, mu = 0.25 alpha_s; D from Lorenzo 2024;
# eta from Strobl. The two drugs differ only in decay rate and dose cap.
_PROSTATE: dict[str, Any] = dict(
    _BREAST,
    final_time=1500.0,
    candidate_times=tuple(float(t) for t in range(1500)),
    growth_rate_sensitive=0.0278,
    growth_rate_resistant=0.02085,
    turnover_rate=0.00695,
    diffusion_sensitive=1.26e-3,
    diffusion_resistant=1.26e-3,
    treatment_strength=1.5,
    shear_modulus=1600.0,
    poisson_ratio=0.4,
    force_coupling=221.0,
    stress_sensitivity=8.0e-4,
)

_GLIOBLASTOMA: dict[str, Any] = dict(
    _BREAST,
    time_step=0.05,
    domain_radius=70.0,
    final_time=1500.0,
    candidate_times=tuple(float(t) for t in range(1500)),
    growth_rate_sensitive=0.012,
    growth_rate_resistant=0.009,
    turnover_rate=0.003,
    diffusion_sensitive=0.13,
    diffusion_resistant=0.13,
    treatment_strength=12.0,
    drug_decay_rate=7.9,
    max_concentration_increment=1.0,
    shear_modulus=690.0,
    poisson_ratio=0.45,
    force_coupling=49.0,
    stress_sensitivity=2.0e-4,
)

_PRESETS: dict[str, dict[str, Any]] = {
    "glioblastoma": _GLIOBLASTOMA,
    "breast": _BREAST,
    "prostate_abiraterone": dict(_PROSTATE, drug_decay_rate=1.1, max_concentration_increment=1.0),
    "prostate_docetaxel": dict(_PROSTATE, drug_decay_rate=0.143, max_concentration_increment=0.5),
    # The configuration behind the paper results.
    "paper": {},
    # Fast runs.
    "quick": dict(
        mesh_max_size=0.3,
        optimization_max_iterations=2,
        optimization_population_size=2,
    ),
    # Comparison without mechanical feedback on cell spreading.
    "no_mechanics": dict(mechanics_enabled=False),
    "strong_mechanics": dict(stress_sensitivity=300.0, domain_radius=2.0),
    "tradeoff": dict(
    model="radial",
    lumping=False,
    final_time=20.0,
    time_step=0.03125,
    candidate_times=tuple(float(t) for t in range(20)),
    domain_radius=2.0,
    treatment_strength=3.0,
    growth_rate_resistant=0.25,
    initial_peak_occupancy=0.95,
    initial_tumor_width=0.4,
    turnover_rate = 0.15,
    ),
    "adaptive": dict(
        model="radial",
        lumping=False,
        final_time=200.0,
        time_step=0.125,
        candidate_times=tuple(1.0 * t for t in range(200)),
        domain_radius=2.0,
        turnover_rate=0.15,
        growth_rate_resistant=0.25,
        treatment_strength=3.0,
        initial_peak_occupancy=0.7,
        initial_tumor_width=0.4,
        progression_multiplier=2.0,
        optimization_workers=32,
        optimization_max_iterations=150,
    ),
}


def preset_names() -> tuple[str, ...]:
    return tuple(_PRESETS)


def get_config(name: str = "paper", **overrides: Any) -> Config:
    if name not in _PRESETS:
        raise ValueError(f"unknown preset {name!r}; choose from {', '.join(_PRESETS)}")
    unknown = set(overrides) - set(_PAPER)
    if unknown:
        raise ValueError(f"unknown config fields: {', '.join(sorted(unknown))}")
    return Config(**{**_PAPER, **_PRESETS[name], **overrides})
