"""Standalone experimental JAX radiative transfer."""

import operator

import jax
import jax.numpy as jnp
import numpy as np

from .opacities import load_resampled
from .transmission import resident_spectrum


class Radtran:
    """Resident float64, 1D transit solver using resampled HDF5 opacities.

    Enable JAX float64 (for example with JAX_ENABLE_X64=1) before setup.
    The species list and molecular weights in atomic mass units are fixed
    at setup. Rayleigh tables are computed once on the host.
    """

    def __init__(self, opacity_filename, species, molecular_weights, *,
                 wavelength_range=None, tile_size=1024, include_rayleigh=True):
        if not jax.config.x64_enabled:
            raise ValueError("Radtran requires JAX float64. Set JAX_ENABLE_X64=1 before setup.")
        tile_size = operator.index(tile_size)
        if tile_size <= 0:
            raise ValueError("tile_size must be positive")
        species = tuple(species)
        weights = np.asarray(molecular_weights, dtype=np.float64)
        if (not species or len(set(species)) != len(species) or weights.shape != (len(species),)
                or not np.all(np.isfinite(weights)) or np.any(weights <= 0)):
            raise ValueError("provide unique species with one finite positive molecular weight each")
        wavelength, grid = load_resampled(
            opacity_filename, species, wavelength_range, tile_size, include_rayleigh,
        )
        cpu = jax.devices("cpu")[0]
        self.wavelength, self._grid, self._species_mu = jax.device_put((wavelength, grid, weights), cpu)
        self._tile_size = min(tile_size, wavelength.size)

    def spectrum(self, pressure_bar, temperature_k, mixing_ratios, *,
                 planet_radius_cm, planet_mass_g, star_radius_cm, reference_pressure_bar):
        """Return (wavelength in microns, transit depth) as JAX arrays.

        Supply positive, strictly increasing level pressures, positive level
        temperatures, and nonnegative mixing ratios (species by level) with
        positive totals per level. The positive radii and mass use CGS units.
        The reference pressure lies within the grid and is rounded up to a
        grid level. Its discrete anchor has zero derivative within a cell.
        Use jax.vmap to evaluate a batch of atmospheres.
        """
        pressure, temperature, mixing, radius, mass, star, reference = (
            jnp.asarray(value, dtype=jnp.float64) for value in (
                pressure_bar, temperature_k, mixing_ratios, planet_radius_cm,
                planet_mass_g, star_radius_cm, reference_pressure_bar,
            )
        )
        if pressure.ndim != 1 or pressure.size < 2 or temperature.shape != pressure.shape:
            raise ValueError("provide at least two pressure levels and matching temperatures")
        if mixing.shape != (self._species_mu.size, pressure.size):
            raise ValueError("mixing_ratios must have shape (species, pressure levels)")
        if any(value.ndim != 0 for value in (radius, mass, star, reference)):
            raise ValueError("radii, mass, and reference pressure must be scalars")
        depth = resident_spectrum(self._grid, self._species_mu, self.wavelength,
                                  pressure, temperature, mixing, radius, mass, star,
                                  reference, self._tile_size)
        return self.wavelength, depth


__all__ = ["Radtran"]
