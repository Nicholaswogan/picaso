"""Standalone experimental JAX radiative transfer."""

import operator
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike
import numpy as np

from .molecular_weights import get_weights
from .opacities import ResampledOpacitySource, select_opacity_rows
from .rayleigh import cross_sections
from .transmission import OpacityTile, _R_EARTH_CGS, prepare_spectrum, resident_spectrum, transit_tile

_M_EARTH_CGS = 5.972167867791379e27
_R_SUN_CGS = 6.957e10
_DEFAULT_TILE_SIZE = 4096
# Cap the number of opacity contributions in each unrolled group.
_GPU_OPACITY_UNROLL = 9


class Atmosphere(NamedTuple):
    """Level pressures in bar, temperatures in kelvin, and volume mixing ratios.

    Mixing ratios have shape (species, level) in the solver's species order.
    Reference pressure in bar sets the level where the planetary radius applies.
    """

    pressures: ArrayLike
    temperatures: ArrayLike
    mixing_ratios: ArrayLike
    reference_pressure: ArrayLike = 1.0


class Planet(NamedTuple):
    """Planetary radius and mass in Earth units."""

    radius: ArrayLike
    mass: ArrayLike


class Star(NamedTuple):
    """Stellar radius in solar units."""

    radius: ArrayLike


class Radtran:
    """Transit solver using resampled HDF5 opacities.

    Enable JAX float64 (for example with JAX_ENABLE_X64=1) for the default
    precision. Experimental float32 is available with resident tables.
    The species list and molecular weights in atomic mass units are fixed
    at setup. If weights are omitted, unlabeled elements use their most
    abundant isotope. Pass explicit weights in species order to override
    the lookup. The opacity mode controls whether tables are preloaded or read
    a wavelength tile at a time. Select ``device="gpu"`` to load resident
    tables and compute spectra on the first GPU. The default is ``"cpu"``.
    The default ``tile_size="recommended"`` selects a width for the opacity
    mode and device at setup. GPU uses the full selected wavelength grid.
    """

    def __init__(self, opacity_filename, species, molecular_weights=None, *,
                 wavelength_range=None, tile_size="recommended", include_rayleigh=True,
                 opacity_mode="resident", precision="float64", device="cpu"):
        if precision not in ("float32", "float64"):
            raise ValueError("precision must be 'float32' or 'float64'")
        if precision == "float32" and opacity_mode == "streamed":
            raise ValueError("experimental float32 currently requires resident opacities")
        if precision == "float64" and not jax.config.x64_enabled:
            raise ValueError("Radtran requires JAX float64. Set JAX_ENABLE_X64=1 before setup.")
        self._dtype = np.dtype(precision)
        if isinstance(tile_size, str):
            if tile_size != "recommended":
                raise ValueError("tile_size must be a positive integer or 'recommended'")
        else:
            tile_size = operator.index(tile_size)
            if tile_size <= 0:
                raise ValueError("tile_size must be positive")
        if opacity_mode not in ("resident", "streamed"):
            raise ValueError("opacity_mode must be 'resident' or 'streamed'")
        if device not in ("cpu", "gpu"):
            raise ValueError("device must be 'cpu' or 'gpu'")
        if device == "gpu" and opacity_mode == "streamed":
            raise ValueError("GPU execution requires resident opacities")
        species = tuple(species)
        if not species or len(set(species)) != len(species):
            raise ValueError("provide a nonempty list of unique species")
        if molecular_weights is None:
            try:
                molecular_weights = get_weights(species)
            except (IndexError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"could not infer molecular weights for {species!r}. Pass molecular_weights explicitly."
                ) from exc
        weights = np.asarray(molecular_weights, dtype=np.float64)
        if (weights.shape != (len(species),) or not np.all(np.isfinite(weights))
                or np.any(weights <= 0)):
            raise ValueError("provide one finite positive molecular weight per species")
        self._species = species
        self._device = jax.devices(device)[0]
        self._opacity_unroll = _GPU_OPACITY_UNROLL if device == "gpu" else 1
        self._include_rayleigh = include_rayleigh
        source = ResampledOpacitySource(opacity_filename, species, wavelength_range)
        if tile_size == "recommended":
            tile_size = self._recommended_tile_size(source, opacity_mode, device)
        self.wavelength, self._axes, self._species_mu, self._encoding = self._put_inputs(
            (source.wavelength, source.axes, weights, source.encoding),
        )
        self._tile_size = min(tile_size, self.wavelength.size)
        self._source = source if opacity_mode == "streamed" else None
        if self._source is None:
            width = ((self.wavelength.size + self._tile_size - 1) // self._tile_size) * self._tile_size
            tables = source.allocate(width)
            with source.open() as file:
                source.read(file, 0, tables)
            self._tables = OpacityTile(*self._put_inputs(tables),
                                       self._rayleigh_tile(source.wavelength, width))

    @staticmethod
    def _recommended_tile_size(source, opacity_mode, device):
        if opacity_mode == "streamed":
            return source.wavelength_chunk_size or _DEFAULT_TILE_SIZE
        if device == "gpu":
            return source.wavelength.size
        return _DEFAULT_TILE_SIZE

    def _put_inputs(self, inputs):
        def cast(array):
            if np.issubdtype(array.dtype, np.floating):
                return array.astype(self._dtype, copy=False)
            return array

        return jax.device_put(jax.tree_util.tree_map(cast, inputs), self._device)

    def _rayleigh_tile(self, wavelength, width):
        if not self._include_rayleigh:
            with jax.default_device(self._device):
                return jnp.zeros((len(self.species), width), dtype=self._dtype)
        if wavelength.size < width:
            # An infinite wavelength gives zero scattering in the padded columns.
            wavelength = np.pad(wavelength, (0, width - wavelength.size), constant_values=np.inf)
        return cross_sections(self._put_inputs(wavelength), self.species)

    @property
    def device(self):
        """JAX device that holds the opacity data and spectra."""
        return self._device

    @property
    def tile_size(self):
        """Resolved number of wavelengths per calculation tile."""
        return self._tile_size

    @property
    def species(self):
        """Species names in mixing-ratio row order."""
        return self._species

    def spectrum(self, atmosphere: Atmosphere, planet: Planet, *, star: Star):
        """Return (wavelength in microns, transit depth) as JAX arrays.

        Supply positive, strictly increasing level pressures, positive level
        temperatures, and nonnegative mixing ratios (species by level) with
        positive totals per level. Radii and mass must be positive.
        The reference pressure lies within the grid and is rounded up to a
        grid level. Its discrete anchor has zero derivative within a cell.
        Profiles that extend beyond a finite hydrostatic solution return NaN
        transit depths.
        Resident spectra support JAX transformations such as jit, grad, and
        vmap. Both outputs stay on the selected device. Streamed spectra run
        a host I/O loop and are called eagerly.
        """
        if (not isinstance(atmosphere, Atmosphere)
                or not isinstance(planet, Planet)
                or not isinstance(star, Star)):
            raise TypeError("spectrum expects Atmosphere, Planet, and Star inputs")
        pressure, temperature, mixing, radius, mass, star_radius, reference = (
            jax.device_put(jnp.asarray(value, dtype=self._dtype), self._device) for value in (
                atmosphere.pressures, atmosphere.temperatures, atmosphere.mixing_ratios,
                planet.radius, planet.mass, star.radius, atmosphere.reference_pressure,
            )
        )
        if pressure.ndim != 1 or pressure.size < 2 or temperature.shape != pressure.shape:
            raise ValueError("provide at least two pressure levels and matching temperatures")
        if mixing.shape != (len(self.species), pressure.size):
            raise ValueError("mixing_ratios must have shape (species, pressure levels)")
        if any(value.ndim != 0 for value in (radius, mass, star_radius, reference)):
            raise ValueError("radii, mass, and reference pressure must be scalars")
        inputs = (pressure, temperature, mixing, radius * _R_EARTH_CGS,
                  mass * _M_EARTH_CGS, star_radius * _R_SUN_CGS, reference)
        if self._source is None:
            depth = resident_spectrum(self._tables, self._axes, self._species_mu,
                                      self.wavelength, *inputs, self._tile_size, self._encoding,
                                      self._opacity_unroll)
        else:
            depth = self._streamed_spectrum(inputs)
        return self.wavelength, depth

    def _streamed_spectrum(self, inputs):
        if any(isinstance(value, jax.core.Tracer) for value in inputs):
            raise TypeError("streamed spectra use host HDF5 I/O and require an eager call")
        atmosphere, geometry, interpolation = prepare_spectrum(self._axes, self._species_mu, *inputs)
        rows, packed = select_opacity_rows(interpolation)
        prepared = atmosphere, geometry, jax.device_put(packed, self._device)
        tile = self._source.allocate_packed(self._tile_size, rows)
        depth = np.empty(self.wavelength.shape, dtype=np.float64)
        with self._source.open() as file:
            for start in range(0, self.wavelength.size, self._tile_size):
                count = self._source.read_packed(file, start, tile, rows)
                wavelength = self._source.wavelength[start:start + count]
                tables = OpacityTile(*jax.device_put(tile, self._device),
                                     self._rayleigh_tile(wavelength, self._tile_size))
                result = transit_tile(tables, self._axes, prepared, 0, self._tile_size, self._encoding)
                # Synchronize before the next read overwrites the host tile.
                depth[start:start + count] = np.asarray(result)[:count]
        return jax.device_put(depth, self._device)


__all__ = ["Atmosphere", "Planet", "Radtran", "Star"]
