"""Standalone experimental JAX radiative transfer."""

import operator
from typing import NamedTuple, Optional

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike
import numpy as np

from .molecular_weights import get_weights
from .opacities import ResampledOpacitySource, opacity_mask, select_opacity_rows
from .rayleigh import cross_sections
from .transmission import (
    OpacityTile, _R_EARTH_CGS, cloud_brackets, prepare_spectrum, resident_spectrum, transit_tile,
)

_M_EARTH_CGS = 5.972167867791379e27
_R_SUN_CGS = 6.957e10
_DEFAULT_TILE_SIZE = 4096
# Cap the number of opacity contributions in each unrolled group.
_GPU_OPACITY_UNROLL = 9


class Atmosphere(NamedTuple):
    """Vertical atmospheric profile for a transmission calculation.

    Parameters
    ----------
    pressures : array_like, shape (n_levels,)
        Positive, strictly increasing level pressures in bar. Provide at
        least two levels.
    temperatures : array_like, shape (n_levels,)
        Positive level temperatures in kelvin.
    mixing_ratios : array_like, shape (n_species, n_levels)
        Nonnegative volume mixing ratios in `Radtran.species` order.
        The sum at each level must be positive.
    reference_pressure : float, optional
        Pressure in bar at which the planetary radius is specified. The
        default is 1.0. Supply a pressure within the grid. The solver uses
        the first level whose pressure is greater than or equal to this value.
    """

    pressures: ArrayLike
    temperatures: ArrayLike
    mixing_ratios: ArrayLike
    reference_pressure: ArrayLike = 1.0


class Planet(NamedTuple):
    """Planetary properties for a transmission calculation.

    Parameters
    ----------
    radius : float
        Positive reference radius in Earth radii.
    mass : float
        Positive planetary mass in Earth masses.
    """

    radius: ArrayLike
    mass: ArrayLike


class Star(NamedTuple):
    """Stellar properties for a transmission calculation.

    Parameters
    ----------
    radius : float
        Positive stellar radius in solar radii.
    """

    radius: ArrayLike


class Clouds(NamedTuple):
    """Layer optical properties of a uniform or patchy cloud.

    Parameters
    ----------
    wavelength : array_like, shape (n_cloud_wavelengths,)
        Finite, positive, strictly increasing wavelengths in microns. A
        single wavelength gives wavelength-independent optical properties.
    pressure : array_like, shape (n_layers,)
        Layer pressures in bar, in atmospheric order. Each must match the
        geometric mean of the corresponding pair of atmospheric levels.
    opd : array_like, shape (n_layers, n_cloud_wavelengths)
        Finite, nonnegative vertical extinction optical depth of each layer.
    w0 : array_like or None, optional
        Single-scattering albedo in [0, 1], with the same shape as `opd`.
        The default is None. Transmission does not use this property.
    g0 : array_like or None, optional
        Scattering asymmetry in [-1, 1], with the same shape as `opd`.
        The default is None. Transmission does not use this property.
    hole_fraction : float or None, optional
        Fraction of the limb covered by the second column, in [0, 1].
        The default is None, which uses a single uniform column.
    hole_opacity_scale : float or None, optional
        Fraction of `opd` retained in the second column, in [0, 1].
        The default is None, which gives a clear second column. Supply a
        scale only when `hole_fraction` is set.
    """

    wavelength: ArrayLike
    pressure: ArrayLike
    opd: ArrayLike
    w0: Optional[ArrayLike] = None
    g0: Optional[ArrayLike] = None
    hole_fraction: Optional[ArrayLike] = None
    hole_opacity_scale: Optional[ArrayLike] = None


class Radtran:
    """Transmission solver using resampled HDF5 opacities.

    Parameters
    ----------
    opacity_filename : str or path_like
        Path to a resampled molecular and continuum opacity file.
    species : iterable of str
        Nonempty collection of unique species names in the order of the
        atmospheric mixing-ratio rows.
    molecular_weights : array_like of float or None, optional
        One finite, positive weight in atomic mass units per species, in
        the same order as `species`. The default is None, which looks up
        the weights using `get_weights` at setup. Unlabeled elements use
        their most abundant isotope.
    wavelength_range : tuple of float or None, optional
        Inclusive lower and upper wavelength bounds in microns. The default
        is None, which selects the full wavelength grid.
    tile_size : int or {"recommended"}, optional
        Positive wavelength count per tile. The default, "recommended",
        uses the full selected grid on GPU and 4096 wavelengths on
        resident CPU. Streamed mode uses the common HDF5 wavelength chunk
        width when all selected opacity datasets share one and 4096
        otherwise. The resolved width is capped at the selected grid size.
    include_rayleigh : bool, optional
        Include Rayleigh scattering. The default is True.
    opacity_mode : {"resident", "streamed"}, optional
        "resident" loads the tables at setup. "streamed" reads one
        wavelength tile at a time from disk and requires a CPU.
        The default is "resident".
    precision : {"float64", "float32"}, optional
        Floating-point precision. The default is "float64", which requires
        enabling JAX 64-bit mode, for example with ``JAX_ENABLE_X64=1``.
        Both precisions are supported in resident and streamed mode.
    device : {"cpu", "gpu"}, optional
        Use the first JAX device on the selected backend. The default is
        "cpu". GPU execution requires resident opacities.
    cpu_opacity_unroll : int or {"full"}, optional
        Unroll factor for the molecular and continuum loops in resident
        and streamed CPU calculations. The default is 1, which keeps the
        loops rolled. A positive integer is capped at the number of
        contributions in each loop. "full" unrolls both loops completely.
        Full unrolling can substantially speed up repeated calculations
        and gradients, depending on the JAX/XLA version, and can increase
        compilation time as more opacity contributions are included.
        This option only applies to CPU execution.

    Attributes
    ----------
    wavelength : jax.Array, shape (n_wavelengths,)
        Selected wavelength grid in microns.
    species : tuple of str
        Species names in mixing-ratio row order.
    tile_size : int
        Resolved maximum number of wavelengths per tile.
    device : jax.Device
        JAX device used for the calculation and its outputs.
    """

    def __init__(self, opacity_filename, species, molecular_weights=None, *,
                 wavelength_range=None, tile_size="recommended", include_rayleigh=True,
                 opacity_mode="resident", precision="float64", device="cpu", cpu_opacity_unroll=1):
        if precision not in ("float32", "float64"):
            raise ValueError("precision must be 'float32' or 'float64'")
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
        if isinstance(cpu_opacity_unroll, str):
            if cpu_opacity_unroll != "full":
                raise ValueError("cpu_opacity_unroll must be a positive integer or 'full'")
        else:
            if isinstance(cpu_opacity_unroll, (bool, np.bool_)):
                raise TypeError("cpu_opacity_unroll must be a positive integer or 'full'")
            cpu_opacity_unroll = operator.index(cpu_opacity_unroll)
            if cpu_opacity_unroll <= 0:
                raise ValueError("cpu_opacity_unroll must be positive")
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
        self._include_rayleigh = include_rayleigh
        source = ResampledOpacitySource(opacity_filename, species, wavelength_range)
        if device == "gpu":
            self._opacity_unroll = _GPU_OPACITY_UNROLL
        else:
            max_unroll = max(1, source.axes.molecular_species.size, source.axes.continuum_primary.size)
            self._opacity_unroll = (max_unroll if cpu_opacity_unroll == "full"
                                    else min(cpu_opacity_unroll, max_unroll))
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

    def spectrum(self, atmosphere: Atmosphere, planet: Planet, *, star: Star,
                 clouds: Optional[Clouds] = None, exclude_mol=None):
        """Compute a transmission spectrum for one atmosphere.

        Parameters
        ----------
        atmosphere : Atmosphere
            Vertical profile with mixing ratios in this solver's species order.
        planet : Planet
            Planetary radius at the reference pressure and planetary mass.
        star : Star
            Stellar radius.
        clouds : Clouds or None, optional
            Layer cloud optical properties. Extinction is interpolated
            linearly in wavelength and held constant beyond each endpoint.
            For patchy clouds, the two column depths are mixed by limb area.
            The default is None for a clear atmosphere.
        exclude_mol : str, list, tuple, set, dict, or None, optional
            Species whose opacity contributions to omit. A name or
            collection of names omits all contributions from those species.
            A dict maps species names to one or more of "line",
            "continuum", "rayleigh", or "all". Use exact names from
            `species`. Names absent from the model have no effect.
            A continuum pair is omitted if either partner is excluded
            from continuum. Mixing ratios and hydrostatics still use the
            full atmosphere. The default is None.

        Returns
        -------
        wavelength : jax.Array, shape (n_wavelengths,)
            Selected wavelength grid in microns.
        transit_depth : jax.Array, shape (n_wavelengths,)
            Dimensionless fraction of stellar light blocked at each wavelength.

        Raises
        ------
        TypeError
            If the inputs are of the wrong types or streamed mode is called
            with traced inputs.
        ValueError
            If the pressure, temperature, or mixing-ratio shapes are invalid
            or the reference pressure, radii, or mass are nonscalar. Also
            raised for invalid cloud inputs or exclusion types.

        Notes
        -----
        Both output arrays stay on the selected JAX device. Resident mode
        supports ``jax.jit`` and ``jax.vmap``. Use ``jax.grad`` on a
        scalar objective derived from the spectrum. The reference pressure
        selects a discrete grid level, so its derivative is zero within
        a grid cell. Profiles without a finite hydrostatic solution return
        NaN transit depths. Streamed mode uses host file I/O and requires
        an eager call. When using JAX transformations, capture exclusions
        in the function being transformed. Under JAX transformations, cloud
        inputs must already satisfy their documented grid and value constraints.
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
        cloud = None
        if clouds is not None:
            cloud = self._cloud_inputs(clouds, pressure)
        mask = opacity_mask(self.species, exclude_mol)
        if mask is not None:
            mask = jax.device_put(mask, self._device)
        if self._source is None:
            depth = resident_spectrum(self._tables, self._axes, self._species_mu,
                                      self.wavelength, *inputs, self._tile_size, self._encoding,
                                      self._opacity_unroll, mask, cloud)
        else:
            depth = self._streamed_spectrum(inputs, mask, cloud)
        return self.wavelength, depth

    def _cloud_inputs(self, clouds, pressure):
        if not isinstance(clouds, Clouds):
            raise TypeError("clouds must be a Clouds object")
        wavelength, opd = (
            jax.device_put(jnp.asarray(value, dtype=self._dtype), self._device)
            for value in (clouds.wavelength, clouds.opd)
        )
        if wavelength.ndim != 1 or wavelength.size == 0:
            raise ValueError("cloud wavelength must be a nonempty one-dimensional grid")
        if np.shape(clouds.pressure) != (pressure.size - 1,):
            raise ValueError("cloud pressure must have one entry per atmospheric layer")
        shape = (pressure.size - 1, wavelength.size)
        for name, value in (("opd", opd), ("w0", clouds.w0), ("g0", clouds.g0)):
            if value is not None and np.shape(value) != shape:
                raise ValueError(f"cloud {name} must have shape (layers, cloud wavelengths)")

        patch = None
        fraction, scale = clouds.hole_fraction, clouds.hole_opacity_scale
        if fraction is not None:
            patch = tuple(None if value is None else
                          jax.device_put(jnp.asarray(value, dtype=self._dtype), self._device)
                          for value in (fraction, scale))
            if any(value.ndim != 0 for value in patch if value is not None):
                raise ValueError("cloud hole_fraction and hole_opacity_scale must be scalars")
        elif scale is not None:
            raise ValueError("cloud hole_opacity_scale requires hole_fraction")

        if not any(isinstance(value, jax.core.Tracer) for value in (pressure, wavelength, opd)):
            grid = np.asarray(clouds.wavelength, dtype=self._dtype)
            if not (np.isfinite(grid).all() and (grid > 0).all() and (np.diff(grid) > 0).all()):
                raise ValueError("cloud wavelengths must be finite, positive, and strictly increasing")
            root_pressure = np.sqrt(np.asarray(pressure))
            if not isinstance(clouds.pressure, jax.core.Tracer) and not np.allclose(
                clouds.pressure, root_pressure[:-1] * root_pressure[1:], rtol=1e-6, atol=0,
            ):
                raise ValueError("cloud pressure grid must match the atmospheric layer pressures")
            for name, value, low, high in (
                ("opd", clouds.opd, 0, np.inf), ("w0", clouds.w0, 0, 1), ("g0", clouds.g0, -1, 1),
                ("hole_fraction", fraction, 0, 1), ("hole_opacity_scale", scale, 0, 1),
            ):
                if value is None or isinstance(value, jax.core.Tracer):
                    continue
                array = value if isinstance(value, jax.Array) else np.asarray(value)
                xp = jnp if isinstance(array, jax.Array) else np
                if not xp.all(xp.isfinite(array) & (array >= low) & (array <= high)):
                    raise ValueError(f"cloud {name} must be finite and within [{low}, {high}]")
        return wavelength, opd, patch

    def _streamed_spectrum(self, inputs, mask, cloud):
        if any(isinstance(value, jax.core.Tracer) for value in jax.tree_util.tree_leaves((inputs, cloud))):
            raise TypeError("streamed spectra use host HDF5 I/O and require an eager call")
        atmosphere, geometry, interpolation = prepare_spectrum(self._axes, self._species_mu, *inputs)
        rows, packed = select_opacity_rows(interpolation)
        prepared = atmosphere, geometry, jax.device_put(packed, self._device)
        tile = self._source.allocate_packed(self._tile_size, rows)
        depth = np.empty(self.wavelength.shape, dtype=self._dtype)
        cloud_opacity = None
        if cloud is not None:
            grid, opd, patch = cloud
            cloud_opacity = opd, cloud_brackets(grid, self.wavelength, self._tile_size), patch
        with self._source.open() as file:
            for start in range(0, self.wavelength.size, self._tile_size):
                count = self._source.read_packed(file, start, tile, rows)
                wavelength = self._source.wavelength[start:start + count]
                tables = OpacityTile(*self._put_inputs(tile),
                                     self._rayleigh_tile(wavelength, self._tile_size))
                result = transit_tile(tables, self._axes, prepared, 0, self._tile_size, self._encoding,
                                      opacity_unroll=self._opacity_unroll, mask=mask, cloud=cloud_opacity,
                                      cloud_start=start)
                # Synchronize before the next read overwrites the host tile.
                depth[start:start + count] = np.asarray(result)[:count]
        return jax.device_put(depth, self._device)


__all__ = ["Atmosphere", "Clouds", "Planet", "Radtran", "Star"]
