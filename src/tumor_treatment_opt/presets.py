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

_PRESETS: dict[str, dict[str, Any]] = {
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
    # Breast cancer archetype, where we use the values from literature.
    # Units: time in days, length in mm, stress in Pa; densities normalized by theta
    # (theta = 1.77e5 cells/mm^3, Weis et al. 2013; Jarrett et al. 2018).
    "breast": dict(
        model="radial_jax",
        lumping=False,
        time_stepping="semi_implicit",
        time_order="BDF2",
        # Geometry and time: year of therapy.
        domain_radius=40.0,             # mm
        mesh_max_size=0.05,             # mm
        final_time=365.0,               # days (24 weeks)
        time_step=0.25,                 # days
        candidate_times=tuple(float(t) for t in range(365)),  # daily doses
        # Growth and spreading.
        growth_rate_sensitive=0.08,     # 1/day, Weis et al. 2017 (fitted, 0.08-0.1)
        growth_rate_resistant=0.06,     # 1/day, cost of resistance 0.25 (Strobl et al. 2021: 0-0.5)
        turnover_rate=0.02,             # 1/day, 0.25 * alpha_s (Strobl et al. 2021: 0-0.5 * alpha_s)
        carrying_capacity=1.0,          # normalized
        diffusion_sensitive=4.2e-3,     # mm^2/day, Jarrett et al. 2018
        diffusion_resistant=4.2e-3,     # mm^2/day, assumption: equal to sensitive
        # Initial tumor: around 2-3 cm lesion, low pre-existing resistance.
        initial_peak_occupancy=0.5,     # Strobl et al. 2021: 0.25-0.75 of carrying capacity
        initial_resistant_fraction=0.01,  # Strobl et al. 2021
        initial_tumor_width=5.0,        # mm
        # Treatment: single drug with doxorubicin-like decay.
        treatment_strength=1.5,         # Strobl et al. 2021
        drug_decay_rate=0.5,            # 1/day, doxorubicin (Wu et al. 2022: 0.01-0.6)
        max_concentration_increment=0.5,
        # Mechanics (Weis et al. 2017; Jarrett et al. 2018, 2020).
        mechanics_enabled=True,
        shear_modulus=7500.0,           # Pa, McKnight et al. 2002 (fibroglandular)
        poisson_ratio=0.45,             # Weis et al. 2013
        force_coupling=3930.0,          # Pa; Weis et al. 2017 lambda = 2.5e-3 per cell/voxel, times theta_voxel = 1.77e5 cells/mm^3 * 8.9 mm^3 (DW-MRI voxel 1.33x1.33x5 mm) = 1.57e6, since N is normalized here
        # Outcome.
        remission_window=14.0,          # days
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
