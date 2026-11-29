"""Standalone experimental JAX radiative transfer."""

import operator

import jax
import jax.numpy as jnp
import numpy as np

from .opacities import ResampledOpacitySource, select_opacity_rows
from .transmission import prepare_spectrum, resident_spectrum, transit_tile


class Radtran:
    """Float64 CPU transit solver using resampled HDF5 opacities.

    Enable JAX float64 (for example with JAX_ENABLE_X64=1) before setup.
    The species list and molecular weights in atomic mass units are fixed
    at setup. The opacity mode controls whether tables are preloaded or read
    a wavelength tile at a time.
    """

    def __init__(self, opacity_filename, species, molecular_weights, *,
                 wavelength_range=None, tile_size=1024, include_rayleigh=True,
                 opacity_mode="resident"):
        if not jax.config.x64_enabled:
            raise ValueError("Radtran requires JAX float64. Set JAX_ENABLE_X64=1 before setup.")
        tile_size = operator.index(tile_size)
        if tile_size <= 0:
            raise ValueError("tile_size must be positive")
        if opacity_mode not in ("resident", "streamed"):
            raise ValueError("opacity_mode must be 'resident' or 'streamed'")
        species = tuple(species)
        weights = np.asarray(molecular_weights, dtype=np.float64)
        if (not species or len(set(species)) != len(species) or weights.shape != (len(species),)
                or not np.all(np.isfinite(weights)) or np.any(weights <= 0)):
            raise ValueError("provide unique species with one finite positive molecular weight each")
        source = ResampledOpacitySource(opacity_filename, species, wavelength_range, include_rayleigh)
        self._cpu = jax.devices("cpu")[0]
        self.wavelength, self._axes, self._species_mu = jax.device_put(
            (source.wavelength, source.axes, weights), self._cpu,
        )
        self._tile_size = min(tile_size, self.wavelength.size)
        self._source = source if opacity_mode == "streamed" else None
        if self._source is None:
            width = ((self.wavelength.size + self._tile_size - 1) // self._tile_size) * self._tile_size
            tables = source.allocate(width)
            with source.open() as file:
                source.read(file, 0, tables)
            self._tables = jax.device_put(tables, self._cpu)

    def spectrum(self, pressure_bar, temperature_k, mixing_ratios, *,
                 planet_radius_cm, planet_mass_g, star_radius_cm, reference_pressure_bar):
        """Return (wavelength in microns, transit depth) as JAX arrays.

        Supply positive, strictly increasing level pressures, positive level
        temperatures, and nonnegative mixing ratios (species by level) with
        positive totals per level. The positive radii and mass use CGS units.
        The reference pressure lies within the grid and is rounded up to a
        grid level. Its discrete anchor has zero derivative within a cell.
        Resident spectra support JAX transformations such as jit, grad, and
        vmap. Streamed spectra run a host I/O loop and are called eagerly.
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
        inputs = pressure, temperature, mixing, radius, mass, star, reference
        if self._source is None:
            depth = resident_spectrum(self._tables, self._axes, self._species_mu,
                                      self.wavelength, *inputs, self._tile_size)
        else:
            depth = self._streamed_spectrum(inputs)
        return self.wavelength, depth

    def _streamed_spectrum(self, inputs):
        if any(isinstance(value, jax.core.Tracer) for value in inputs):
            raise TypeError("streamed spectra use host HDF5 I/O and require an eager call")
        atmosphere, geometry, interpolation = prepare_spectrum(self._axes, self._species_mu, *inputs)
        rows, packed = select_opacity_rows(interpolation)
        prepared = atmosphere, geometry, jax.device_put(packed, self._cpu)
        tile = self._source.allocate_packed(self._tile_size, rows)
        depth = np.empty(self.wavelength.shape, dtype=np.float64)
        with self._source.open() as file:
            for start in range(0, self.wavelength.size, self._tile_size):
                count = self._source.read_packed(file, start, tile, rows)
                result = transit_tile(jax.device_put(tile, self._cpu), self._axes,
                                      prepared, 0, self._tile_size)
                # Synchronize before the next read overwrites the host tile.
                depth[start:start + count] = np.asarray(result)[:count]
        return jax.device_put(depth, self._cpu)


__all__ = ["Radtran"]
