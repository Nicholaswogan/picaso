"""Rayleigh scattering cross sections for wavelength grids in microns."""

from functools import partial
from math import pi

import jax
import jax.numpy as jnp

_N_REF = 101325.0 / (1.380649e-23 * 273.15) * 1e-6
_LORENTZ_LORENZ = (4.0 / 3.0) * pi * _N_REF
_SCATTERING_PREFACTOR = 24.0 * pi**3 * 1e16 / _N_REF**2
_STP_CORRECTION = 288.15 / 273.15

# Hohm (1993) oscillator fits. The minimum wavelength clamps the fit
# coefficients while the scattering prefactor still uses the input wavelength.
_OSCILLATORS = {
    "CO2": (0.10, 6.00332, 0.22525399, 8.54433, 0.66083749),
    "H2": (0.095, 1.62632, 0.23940245, 1.40105, 0.29486069),
    "NH3": (0.16, 1.28964, 0.08454599, 10.84943, 0.76338846),
    "O2": (0.11, 2.74876, 0.18095751, 4.86007, 0.58545449),
}

# Constant polarizabilities in cm^3 for species without a dispersion fit.
# Metal oxides and hydrides without tabulated values use atomic estimates.
_POLARIZABILITIES = {
    "O3": 3.21e-24, "CO": 1.95e-24, "HCN": 2.59e-24, "PH3": 4.84e-24,
    "SO2": 3.72e-24, "SO3": 4.84e-24, "C2H2": 3.33e-24, "H2S": 3.78e-24,
    "NO": 1.70e-24, "NO2": 3.02e-24, "H3+": 0.385e-24, "OH": 6.965e-24,
    "Na": 24.11e-24, "K": 42.9e-24, "Li": 24.33e-24, "Rb": 47.39e-24,
    "Cs": 59.42e-24, "TiO": 16.9e-24, "VO": 14.4e-24, "AlO": 8.22e-24,
    "SiO": 5.53e-24, "CaO": 23.8e-24, "TiH": 16.9e-24, "MgH": 10.5e-24,
    "NaH": 24.11e-24, "AlH": 8.22e-24, "CrH": 11.6e-24, "FeH": 9.47e-24,
    "CaH": 23.8e-24, "BeH": 5.60e-24, "ScH": 21.2e-24,
}
_KING_FACTORS = {
    "O3": 1.060000, "CO": 1.016995, "C2H2": 1.064385,
    "H2S": 1.001880, "SO2": 1.062638,
}


def _methane(wavelength):
    # Sneep & Ubachs (2005), Hohm (1993), and the refractiveindex.info cutoffs.
    fit = jnp.clip(wavelength, 0.325, 0.633)
    delta = 46662.0e-8 + 4.02e-6 / fit**2
    delta = jnp.where(wavelength < 0.325, 0.000504679, delta)
    delta = jnp.where(wavelength > 0.633, 0.000476653, delta)
    return delta * _STP_CORRECTION, 1.0


def _water(wavelength):
    # Hill & Lawrence (1986) and refractiveindex.info.
    inverse = 1.0 / jnp.clip(wavelength, 0.360, 17.60)
    inverse2 = inverse**2
    delta = (3.011e-2 / (124.40 - inverse2)
             + 7.46e-3 * (0.203 - inverse)
             / (1.03 - 1.98e3 * inverse2 + 8.1e4 * inverse2**2 - 1.7e8 * inverse2**4))
    delta = jnp.where(wavelength < 0.360, 0.000258047, delta)
    return jnp.where(wavelength > 17.60, 0.0, delta), 1.001005


def _helium(wavelength):
    # Cuthbertson & Cuthbertson (1936) and Mansfield & Peck (1969).
    inverse2 = (1.0 / jnp.clip(wavelength, 0.2753, 2.0586))**2
    low = (0.014755297 / (426.29740 - inverse2)) * 1.0018141444038913
    high = 0.01470091 / (423.98 - inverse2)
    delta = jnp.where(wavelength > 0.4801, high, low)
    delta = jnp.where(wavelength < 0.2753, 0.00003578, delta)
    return jnp.where(wavelength > 2.0586, 0.00003469, delta), 1.0


def _nitrogen(wavelength):
    # Sneep & Ubachs (2005), Bates (1984), and Peck & Khanna (1966).
    fit_nu2 = (1e4 / jnp.clip(wavelength, 0.2540, 2.0576))**2
    low = (5677.465e-8 + 318.81874e4 / (14.4e9 - fit_nu2)) * 1.0001468057477378
    high = 6498.2e-8 + 307.43305e4 / (14.4e9 - fit_nu2)
    delta = jnp.where(wavelength > 0.46816, high, low)
    delta = jnp.where(wavelength < 0.2540, 0.00030493, delta)
    delta = jnp.where(wavelength > 2.0576, 0.00027883, delta)
    return delta * _STP_CORRECTION, 1.034 + 3.17e-4 / wavelength**2


_REFRACTIVITIES = {"CH4": _methane, "H2O": _water, "He": _helium, "N2": _nitrogen}
_SUPPORTED_SPECIES = _REFRACTIVITIES.keys() | _OSCILLATORS.keys() | _POLARIZABILITIES.keys()


def _scattering_factor(wavelength, species):
    if species in _REFRACTIVITIES:
        delta, king = _REFRACTIVITIES[species](wavelength)
        # Form n^2 - 1 from n - 1 to retain the refractivity in float32.
        n2_minus_one = delta * (2.0 + delta)
        ratio = n2_minus_one / (3.0 + n2_minus_one)
    elif species in _OSCILLATORS:
        lower, f_par, w_par_sq, f_perp, w_perp_sq = _OSCILLATORS[species]
        energy2 = (1e4 / (219474.6305 * jnp.maximum(wavelength, lower)))**2
        parallel = f_par / (w_par_sq - energy2)
        perpendicular = f_perp / (w_perp_sq - energy2)
        alpha = (parallel + 2.0 * perpendicular) / 3.0
        king = 1.0 + 2.0 * ((parallel - perpendicular) / (3.0 * alpha))**2
        ratio = (_LORENTZ_LORENZ * 0.148184e-24) * alpha
    else:
        ratio = _LORENTZ_LORENZ * _POLARIZABILITIES[species]
        king = _KING_FACTORS.get(species, 1.0)
    return ratio**2 * king


@partial(jax.jit, static_argnames=("species",))
def cross_sections(wavelength, species):
    """Return cross sections in cm²/molecule in (species, wavelength) order."""
    prefactor = _SCATTERING_PREFACTOR / wavelength**4
    return jnp.stack([
        prefactor * _scattering_factor(wavelength, name)
        if name in _SUPPORTED_SPECIES else jnp.zeros_like(wavelength)
        for name in species
    ])
