"""Standalone experimental JAX radiative transfer."""

import operator
import weakref
from dataclasses import dataclass
from typing import NamedTuple, Optional

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike
import numpy as np

from .atmosphere import _R_EARTH_CGS
from .geometry import Phase
from .molecular_weights import get_weights
from .opacities import ResampledOpacitySource, opacity_mask
from .opacity_kernels import OpacityTile, _WavenumberGrid
from .rayleigh import cross_sections
from .reflected import ReflectedSettings, resident_reflected, streamed_reflected
from .thermal import resident_thermal, streamed_thermal
from .transmission import resident_spectrum, streamed_spectrum

_M_EARTH_CGS = 5.972167867791379e27
_R_SUN_CGS = 6.957e10
_AU_CGS = 1.495978707e13
_DEFAULT_TILE_SIZE = 4096
_DEFAULT_GPU_TILE_SIZE = 16384
# Cap the number of opacity contributions in each unrolled group.
_GPU_OPACITY_UNROLL = 9


def _host_array(value):
    """Skip device arrays and tracers to avoid synchronization during validation."""
    if isinstance(value, (jax.Array, jax.core.Tracer)):
        return None
    if isinstance(value, (list, tuple)):
        if any(isinstance(x, (jax.Array, jax.core.Tracer)) for x in jax.tree_util.tree_leaves(value)):
            return None
    return np.asarray(value)


def _check_positive(value, name):
    array = _host_array(value)
    if array is not None and not (np.isfinite(array).all() and (array > 0).all()):
        raise ValueError(f"{name} must be finite and positive")


class Atmosphere(NamedTuple):
    """Vertical atmospheric profile for a radiative transfer calculation.

    Parameters
    ----------
    pressures : array_like, shape (n_levels,)
        Positive, strictly increasing level pressures in bar. Provide at
        least two levels.
    temperatures : array_like, shape (n_levels,)
        Positive level temperatures in kelvin.
    mixing_ratios : array_like, shape (n_species, n_levels)
        Nonnegative volume mixing ratios in `Radtran.species` order.
        The sum at each level must be positive. The solver normalizes
        each level to unit sum before calculating the mean molecular mass.
    reference_pressure : float, optional
        Pressure in bar at which the planetary radius is specified. The
        default is 1.0. Supply a pressure within the grid. The solver uses
        the first level whose pressure is greater than or equal to this value.

    Notes
    -----
    Radtran checks shapes for all inputs and physical values for host
    inputs. When supplying JAX arrays, ensure the values satisfy these
    constraints before moving them to the device.
    """

    pressures: ArrayLike
    temperatures: ArrayLike
    mixing_ratios: ArrayLike
    reference_pressure: ArrayLike = 1.0


class Planet(NamedTuple):
    """Planetary properties for a radiative transfer calculation.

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
    """Stellar properties for transmission or a thermal flux ratio.

    Parameters
    ----------
    radius : float
        Positive stellar radius in solar radii.
    """

    radius: ArrayLike


class StellarSpectrum(NamedTuple):
    """Stellar surface flux on an independent wavelength grid.

    Parameters
    ----------
    wavelength : array_like
        Finite, positive, strictly increasing wavelengths in microns for
        the stellar spectrum.
    flux : array_like
        Positive stellar surface flux in erg s^-1 cm^-2 per cm of wavelength,
        on the supplied wavelength grid.
    """

    wavelength: ArrayLike
    flux: ArrayLike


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


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class Surface:
    """Lower boundary for thermal emission and reflected light.

    Parameters
    ----------
    hard_surface : bool, optional
        Use a surface at the bottom level with the bottom-level temperature
        and emissivity equal to one minus reflectance. The default is False,
        which uses the deep-atmosphere boundary for thermal emission.
        Reflected light uses the supplied lower-boundary reflectance.
    reflectance : float or array_like, optional
        Reflectance in [0, 1]. The default is 0.0. An array requires
        `wavelength` and is interpolated linearly with constant endpoints.
    wavelength : array_like or None, optional
        Finite, positive, strictly increasing wavelengths in microns for
        spectral reflectance. The default is None for scalar reflectance.
    """

    hard_surface: bool = False
    reflectance: ArrayLike = 0.0
    wavelength: Optional[ArrayLike] = None

    def tree_flatten(self):
        return (self.reflectance, self.wavelength), self.hard_surface

    @classmethod
    def tree_unflatten(cls, hard_surface, children):
        return cls(hard_surface, *children)


class TransmissionSpectrum(NamedTuple):
    """Transmission spectrum and its wavelength grid.

    Attributes
    ----------
    wavelength : jax.Array, shape (n_wavelengths,)
        Selected wavelength grid in microns.
    transit_depth : jax.Array, shape (n_wavelengths,)
        Dimensionless fraction of stellar light blocked at each wavelength.
    """

    wavelength: jax.Array
    transit_depth: jax.Array


class ThermalSpectrum(NamedTuple):
    """Top-of-atmosphere thermal spectrum.

    Attributes
    ----------
    wavelength : jax.Array
        Selected wavelength grid in microns.
    flux : jax.Array
        Disk-integrated upward thermal flux in erg s^-1 cm^-2 per cm
        of wavelength.
    fpfs : jax.Array or None
        Dimensionless planet-to-star flux ratio, if a stellar spectrum
        was supplied.
    """

    wavelength: jax.Array
    flux: jax.Array
    fpfs: Optional[jax.Array] = None


class ReflectedSpectrum(NamedTuple):
    """Top-of-atmosphere reflected spectrum.

    Attributes
    ----------
    wavelength : jax.Array
        Selected wavelength grid in microns.
    albedo : jax.Array
        Disk-integrated, phase-dependent reflected albedo. At full phase
        this is the geometric albedo.
    fpfs : jax.Array or None
        Dimensionless planet-to-star reflected flux ratio, if the orbital
        distance was provided.
    """

    wavelength: jax.Array
    albedo: jax.Array
    fpfs: Optional[jax.Array] = None


class Radtran:
    """Transmission, thermal emission, and reflected light with resampled opacities.

    Parameters
    ----------
    opacity_filename : str or path_like
        Path to a PICASO v2 resampled HDF5 opacity file.
    species : iterable of str
        Nonempty collection of unique species names in the order of the
        atmospheric mixing-ratio rows. Include "e-" for free electrons
        and "H-" for the negative hydrogen ion when modeling their continua.
    molecular_weights : array_like of float or None, optional
        One finite, positive weight in atomic mass units per species, in
        the same order as `species`. The default is None, which looks up
        the weights using `get_weights` at setup. Unlabeled elements use
        their most abundant isotope.
    wavelength_range : tuple of float or None, optional
        Inclusive lower and upper wavelength bounds in microns. The default
        is None, which selects the full wavelength grid.
    opacity_mode : {None, "resident", "streamed", "streamed_cached"}, optional
        The default (None) selects "streamed" on CPU and "resident" on GPU.
        "resident" loads the selected opacity tables at setup.
        "streamed" opens the file for each wavelength tile on CPU.
        "streamed_cached" also streams on CPU but keeps datasets open
        across calls to reuse HDF5's chunk caches. This can use more RAM
        per dataset. Use ``with Radtran(...) as model:`` or ``model.close()``
        to release the caches promptly.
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
    molecular_species : tuple of str
        Species with selected molecular line tables, before per-call exclusions.
    continuum_processes : tuple of str
        Selected continuum dataset names, including binary pairs and
        single-absorber processes, before per-call exclusions.
    device : jax.Device
        JAX device used for the calculation and its outputs.
    """

    def __init__(self, opacity_filename, species, molecular_weights=None, *,
                 wavelength_range=None,
                 opacity_mode=None, precision="float64", device="cpu", cpu_opacity_unroll=1):
        if precision not in ("float32", "float64"):
            raise ValueError("precision must be 'float32' or 'float64'")
        if precision == "float64" and not jax.config.x64_enabled:
            raise ValueError("Set JAX_ENABLE_X64=1 before starting Python or pass precision='float32'.")
        self._dtype = np.dtype(precision)
        if device not in ("cpu", "gpu"):
            raise ValueError("device must be 'cpu' or 'gpu'")
        if opacity_mode is None:
            opacity_mode = "resident" if device == "gpu" else "streamed"
        if opacity_mode not in ("resident", "streamed", "streamed_cached"):
            raise ValueError("opacity_mode must be None, 'resident', 'streamed' or 'streamed_cached'")
        if device == "gpu" and opacity_mode != "resident":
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
        if isinstance(species, (str, bytes)):
            raise TypeError("Pass a sequence of species names, e.g. ['CO'] for one gas.")
        species = tuple(species)
        if not all(isinstance(name, str) and name.strip() for name in species):
            raise ValueError("species names must be nonempty strings")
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
        source = ResampledOpacitySource(opacity_filename, species, wavelength_range)
        self.molecular_species = tuple(species[i] for i in source.axes.molecular_species)
        self.continuum_processes = source.continuum_processes
        if device == "gpu":
            self._opacity_unroll = _GPU_OPACITY_UNROLL
        else:
            max_unroll = max(1, source.axes.molecular_species.size, source.axes.continuum_primary.size)
            self._opacity_unroll = (max_unroll if cpu_opacity_unroll == "full"
                                    else min(cpu_opacity_unroll, max_unroll))
        self._recommended_width = self._recommended_tile_size(source, opacity_mode, device)
        self.wavelength, self._axes, self._species_mu, self._encoding = self._put_inputs(
            (source.wavelength, source.axes, weights, source.encoding),
        )
        self._source = source if opacity_mode != "resident" else None
        if opacity_mode == "streamed_cached":
            source.cache_datasets()
            # Compiled callbacks can outlive the model and retain the source.
            weakref.finalize(self, source.close)
        if self._source is None:
            width = self.wavelength.size
            tables = source.allocate(width)
            with source.open() as file:
                source.read(file, 0, tables)
            # Interpolation weights promote the selected entries to the solve precision.
            self._tables = OpacityTile(
                *jax.device_put(tables, self._device), cross_sections(self.wavelength, self.species),
            )

    @staticmethod
    def _recommended_tile_size(source, opacity_mode, device):
        if opacity_mode != "resident":
            return source.wavelength_chunk_size or _DEFAULT_TILE_SIZE
        if device == "gpu":
            return _DEFAULT_GPU_TILE_SIZE
        return _DEFAULT_TILE_SIZE

    def _put_inputs(self, inputs):
        def cast(array):
            if np.issubdtype(array.dtype, np.floating):
                return array.astype(self._dtype, copy=False)
            return array

        return jax.device_put(jax.tree_util.tree_map(cast, inputs), self._device)

    @property
    def device(self):
        """JAX device that holds the opacity data and spectra."""
        return self._device

    def close(self):
        """Release cached HDF5 datasets. Subsequent calls stream without caching.

        Safe to call repeatedly. Resident models keep their device arrays.
        """
        if self._source is not None:
            self._source.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _resolve_tile_size(self, tile_size):
        if isinstance(tile_size, str):
            if tile_size != "recommended":
                raise ValueError("tile_size must be a positive integer or 'recommended'")
            tile_size = self._recommended_width
        else:
            if isinstance(tile_size, (bool, np.bool_)):
                raise TypeError("tile_size must be a positive integer or 'recommended'")
            tile_size = operator.index(tile_size)
            if tile_size <= 0:
                raise ValueError("tile_size must be positive")
        return min(tile_size, self.wavelength.size)

    @property
    def species(self):
        """Species names in mixing-ratio row order."""
        return self._species

    def transmission_spectrum(self, atmosphere: Atmosphere, planet: Planet, *, star: Star,
                              clouds: Optional[Clouds] = None, exclude_mol=None,
                              tile_size="recommended") -> TransmissionSpectrum:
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
        tile_size : int or {"recommended"}, optional
            Positive wavelength count per tile. The default, "recommended",
            uses up to 16384 wavelengths on GPU and 4096 on resident CPU.
            Streamed mode uses the common HDF5 wavelength chunk width when
            all selected opacity datasets share one and 4096 otherwise.
            All widths are capped at the selected grid size. On GPU, use a
            smaller width if memory is tight, or try the full grid to reduce
            single-spectrum latency when memory permits. Keep this argument
            static when using JAX transformations.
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
        result : TransmissionSpectrum
            Wavelengths and transit depths on the selected JAX device.

        Raises
        ------
        TypeError
            If the inputs are of the wrong types.
        ValueError
            If the pressure, temperature, or mixing-ratio shapes are invalid
            or the reference pressure, radii, or mass are nonscalar. Also
            raised for invalid cloud inputs or exclusion types.

        Notes
        -----
        All opacity modes support JAX transformations, including
        ``jax.jit``, ``jax.vmap``, and forward- and reverse-mode autodiff.
        Streamed mode reads pressure and temperature bracket rows on the
        host from a fixed, read-only opacity file. Reverse mode rereads
        tiles to bound working memory. The reference pressure selects a
        discrete grid level, so its derivative is zero within a grid cell.
        Profiles without a finite hydrostatic solution return NaN transit
        depths. Capture exclusions in the function being transformed and
        supply cloud inputs that satisfy their grid and value constraints.
        """
        tile_size = self._resolve_tile_size(tile_size)
        if not isinstance(star, Star):
            raise TypeError("transmission_spectrum expects a Star input")
        pressure, temperature, mixing, radius, mass, reference = self._column_inputs(atmosphere, planet)
        star_radius = jax.device_put(jnp.asarray(star.radius, dtype=self._dtype), self._device)
        if star_radius.ndim != 0:
            raise ValueError("stellar radius must be a scalar")
        _check_positive(star.radius, "stellar radius")
        inputs = pressure, temperature, mixing, radius, mass, star_radius * _R_SUN_CGS, reference
        cloud, mask = self._scene_inputs(clouds, pressure, exclude_mol)
        if self._source is None:
            depth = resident_spectrum(self._tables, self._axes, self._species_mu,
                                      self.wavelength, *inputs, tile_size, self._encoding,
                                      self._opacity_unroll, mask, cloud)
        else:
            depth = streamed_spectrum(
                self._source, self.species, self._axes, self._species_mu, self.wavelength,
                inputs, tile_size, self._encoding, self._opacity_unroll, mask, cloud,
            )
        return TransmissionSpectrum(self.wavelength, depth)

    spectrum = transmission_spectrum

    def thermal_spectrum(self, atmosphere: Atmosphere, planet: Planet, *,
                         surface: Optional[Surface] = None, star: Optional[Star] = None,
                         stellar_spectrum: Optional[StellarSpectrum] = None,
                         clouds: Optional[Clouds] = None, exclude_mol=None, tile_size="recommended"):
        """Compute the top-of-atmosphere thermal spectrum for one atmosphere.

        Parameters
        ----------
        atmosphere : Atmosphere
            Vertical profile with mixing ratios in this solver's species order.
        planet : Planet
            Reference radius and planetary mass.
        surface : Surface or None, optional
            Lower boundary. The default is the deep atmosphere with zero
            reflectance.
        star : Star or None, optional
            Stellar radius. Required when supplying `stellar_spectrum`.
        stellar_spectrum : StellarSpectrum or None, optional
            Stellar surface flux for a planet-to-star flux ratio. Interpolated
            linearly with constant endpoints. The default returns thermal
            flux alone.
        clouds : Clouds or None, optional
            Layer optical properties, including explicit `w0` and `g0`
            arrays for thermal calculations. The default is None. For
            patchy clouds, the two column fluxes are mixed by area.
        tile_size : int or {"recommended"}, optional
            Positive wavelength count per tile. The default, "recommended",
            uses up to 16384 wavelengths on GPU and 4096 on resident CPU.
            Streamed mode uses the common HDF5 wavelength chunk width when
            all selected opacity datasets share one and 4096 otherwise.
            All widths are capped at the selected grid size. On GPU, use a
            smaller width if memory is tight, or try the full grid to reduce
            single-spectrum latency when memory permits. Keep this argument
            static when using JAX transformations.
        exclude_mol : str, list, tuple, set, dict, or None, optional
            Opacity contributions to omit. See `transmission_spectrum`.

        Returns
        -------
        result : ThermalSpectrum
            Wavelengths, upward thermal flux, and optional planet-to-star
            flux ratio, on the selected JAX device.

        Notes
        -----
        All opacity modes support JIT compilation, batching, and autodiff.
        Streamed mode reads from a fixed, read-only opacity file and rereads
        tiles in reverse mode. Supply valid values when tracing, and capture
        species exclusions and surface boundary type outside differentiated
        inputs. The calculation uses the scattering-weighted asymmetry of
        clouds and Rayleigh scattering.
        """
        tile_size = self._resolve_tile_size(tile_size)
        inputs = self._column_inputs(atmosphere, planet)
        cloud, mask = self._scene_inputs(clouds, inputs[0], exclude_mol, scattering=True)
        surface, surface_props = self._surface_inputs(surface)
        stellar = self._stellar_input(star, stellar_spectrum)
        if self._source is None:
            flux = resident_thermal(self._tables, self._axes, self._species_mu, self.wavelength, *inputs,
                                    tile_size, self._encoding, self._opacity_unroll, mask,
                                    cloud, surface_props, surface.hard_surface)
        else:
            flux = streamed_thermal(
                self._source, self.species, self._axes, self._species_mu, self.wavelength,
                inputs, tile_size, self._encoding, self._opacity_unroll, mask,
                cloud, surface_props, surface.hard_surface,
            )
        if stellar is None:
            return ThermalSpectrum(self.wavelength, flux)
        radius, grid, spectrum = stellar
        ratio = (inputs[3] / radius)**2 * (flux / jnp.interp(self.wavelength, grid, spectrum))
        return ThermalSpectrum(self.wavelength, flux, ratio)

    def reflected_spectrum(self, atmosphere: Atmosphere, planet: Planet, *,
                           settings: Optional[ReflectedSettings] = None, phase: Optional[Phase] = None,
                           surface: Optional[Surface] = None, clouds: Optional[Clouds] = None,
                           orbital_distance=None, exclude_mol=None, tile_size="recommended", angle_group=1):
        """Compute the reflected spectrum of a horizontally uniform planet.

        Parameters
        ----------
        atmosphere : Atmosphere
            Vertical profile with mixing ratios in this solver's species order.
        planet : Planet
            Reference radius and planetary mass.
        settings : ReflectedSettings or None, optional
            Toon scattering options. The default uses quadrature coefficients,
            TTHG_ray direct scattering, N=2 diffuse scattering, and the
            delta-Eddington correction.
        phase : Phase or None, optional
            Phase angle and disk quadrature. The default is symmetric full
            phase. For a phase curve, supply a Phase with fixed node counts.
        surface : Surface or None, optional
            Lambertian lower-boundary reflectance. A spectral reflectance is
            interpolated to the model wavelengths. The default is zero
            reflectance. Reflection uses the reflectance directly.
        clouds : Clouds or None, optional
            Layer optical properties with explicit `w0` and `g0` arrays. For
            patchy clouds, the column intensities are mixed by area.
        orbital_distance : float or None, optional
            Planet-star separation in AU for the reflected flux ratio. The
            default returns albedo alone.
        tile_size : int or {"recommended"}, optional
            Positive wavelength count per tile. The default, "recommended",
            uses up to 16384 wavelengths on GPU and 4096 on resident CPU.
            Streamed mode uses the common HDF5 wavelength chunk width when
            all selected opacity datasets share one and 4096 otherwise.
            All widths are capped at the selected grid size. On GPU, use a
            smaller width if memory is tight, or try the full grid to reduce
            single-spectrum latency when memory permits. Keep this argument
            static when using JAX transformations.
        angle_group : int, optional
            Maximum number of disk quadrature rays solved together. Grouping
            changes how rays are batched and preserves the quadrature.
            The default of 1 keeps temporary memory low. On GPU, try 5 for
            the five-ray full-phase rule (phase=None) or 4 for the default
            8 by 8 Phase grid. If larger groups use too much memory, try
            reducing tile_size while keeping the group size fixed. Benchmark
            with your actual batch size and include gradients if needed.
            Keep this argument static when using JAX transformations.
        exclude_mol : str, list, tuple, set, dict, or None, optional
            Opacity contributions to omit. See `transmission_spectrum`.

        Returns
        -------
        result : ReflectedSpectrum
            Wavelength, phase-dependent albedo, and optional flux ratio.

        Notes
        -----
        This is the top-of-atmosphere Toon spectrum with elastic Rayleigh
        scattering by default. The incident stellar spectrum cancels in
        the normalized elastic albedo. The delta-Eddington correction squares
        the mixture asymmetry, so mixed cloud and Rayleigh optics can differ
        from core PICASO. Set `ReflectedSettings.raman` to "pollack" for the
        wavelength-only correction. All opacity modes support JAX transforms
        with fixed quadrature sizes and scattering choices. Streamed mode reads from
        a fixed, read-only opacity file and rereads tiles in reverse mode.
        """
        tile_size = self._resolve_tile_size(tile_size)
        if isinstance(angle_group, (bool, np.bool_)):
            raise TypeError("angle_group must be a positive integer")
        angle_group = operator.index(angle_group)
        if angle_group <= 0:
            raise ValueError("angle_group must be a positive integer")
        inputs = self._column_inputs(atmosphere, planet)
        cloud, mask = self._scene_inputs(clouds, inputs[0], exclude_mol, scattering=True)
        _, surface_props = self._surface_inputs(surface)
        settings = ReflectedSettings() if settings is None else settings
        if not isinstance(settings, ReflectedSettings):
            raise TypeError("settings must be a ReflectedSettings object")
        leaves, options = settings.tree_flatten()
        names = ("frac_a", "frac_b", "frac_c", "constant_back", "constant_forward")
        bounds = ((-np.inf, np.inf), (-np.inf, np.inf), (0.0, np.inf), (-1.0, 1.0), (-1.0, 1.0))
        values = [self._spectral_input(None, value, name, *bound)[1]
                  for value, name, bound in zip(leaves, names, bounds)]
        settings = ReflectedSettings.tree_unflatten(options, values)
        if phase is not None:
            if not isinstance(phase, Phase):
                raise TypeError("phase must be a Phase object")
            _, angle = self._spectral_input(None, phase.angle, "phase angle", 0.0,
                                            self._dtype.type(2.0 * np.pi))
            phase = Phase(angle, phase.num_gangle, phase.num_tangle)
        distance = None
        if orbital_distance is not None:
            _, distance = self._spectral_input(None, orbital_distance, "orbital distance",
                                               np.finfo(self._dtype).tiny, np.inf)

        if self._source is None:
            albedo = resident_reflected(self._tables, self._axes, self._species_mu, self.wavelength, inputs,
                                        tile_size, self._encoding, self._opacity_unroll, mask,
                                        cloud, surface_props, phase, settings, angle_group)
        else:
            albedo = streamed_reflected(
                self._source, self.species, self._axes, self._species_mu, self.wavelength,
                inputs, tile_size, self._encoding, self._opacity_unroll, mask,
                cloud, surface_props, phase, settings, angle_group,
            )
        flux_ratio = None if distance is None else albedo * ((inputs[3] / _AU_CGS) / distance)**2
        return ReflectedSpectrum(self.wavelength, albedo, flux_ratio)

    def _surface_inputs(self, surface):
        surface = Surface() if surface is None else surface
        if not isinstance(surface, Surface) or not isinstance(surface.hard_surface, bool):
            raise TypeError("surface must be a Surface with a boolean hard_surface")
        return surface, self._spectral_input(surface.wavelength, surface.reflectance, "surface", 0., 1.)

    def _column_inputs(self, atmosphere, planet):
        if not isinstance(atmosphere, Atmosphere) or not isinstance(planet, Planet):
            raise TypeError("expected Atmosphere and Planet inputs")
        pressure, temperature, mixing, radius, mass, reference = (
            jax.device_put(jnp.asarray(value, dtype=self._dtype), self._device) for value in (
                atmosphere.pressures, atmosphere.temperatures, atmosphere.mixing_ratios,
                planet.radius, planet.mass, atmosphere.reference_pressure,
            )
        )
        if pressure.ndim != 1 or pressure.size < 2 or temperature.shape != pressure.shape:
            raise ValueError("provide at least two pressure levels and matching temperatures")
        if mixing.shape != (len(self.species), pressure.size):
            raise ValueError("mixing_ratios must have shape (species, pressure levels)")
        if any(value.ndim != 0 for value in (radius, mass, reference)):
            raise ValueError("radius, mass, and reference pressure must be scalars")
        p = _host_array(atmosphere.pressures)
        if p is not None and not (np.isfinite(p).all() and (p > 0).all() and (p[1:] > p[:-1]).all()):
            raise ValueError("pressures must be finite, positive and strictly increasing")
        x = _host_array(atmosphere.mixing_ratios)
        if x is not None and not (np.isfinite(x).all() and (x >= 0).all() and (x > 0).any(axis=0).all()):
            raise ValueError("mixing ratios must be finite and nonnegative with positive sums")
        _check_positive(atmosphere.temperatures, "temperatures")
        _check_positive(atmosphere.reference_pressure, "reference pressure")
        _check_positive(planet.radius, "planet radius")
        _check_positive(planet.mass, "planet mass")
        return pressure, temperature, mixing, radius * _R_EARTH_CGS, mass * _M_EARTH_CGS, reference

    def _scene_inputs(self, clouds, pressure, exclude_mol, *, scattering=False):
        cloud = None if clouds is None else self._cloud_inputs(clouds, pressure, scattering)
        mask = opacity_mask(self.species, exclude_mol)
        if mask is not None:
            mask = jax.device_put(mask, self._device)
        return cloud, mask

    def _cloud_inputs(self, clouds, pressure, scattering):
        if not isinstance(clouds, Clouds):
            raise TypeError("clouds must be a Clouds object")
        if scattering and (clouds.w0 is None or clouds.g0 is None):
            raise ValueError("scattering clouds require w0 and g0")
        by_wavenumber = isinstance(clouds.wavelength, _WavenumberGrid)
        axis = clouds.wavelength.values if by_wavenumber else clouds.wavelength
        grid, opd = (
            jax.device_put(jnp.asarray(value, dtype=self._dtype), self._device)
            for value in (axis, clouds.opd)
        )
        if grid.ndim != 1 or grid.size == 0:
            raise ValueError("cloud wavelength must be a nonempty one-dimensional grid")
        if np.shape(clouds.pressure) != (pressure.size - 1,):
            raise ValueError("cloud pressure must have one entry per atmospheric layer")
        shape = (pressure.size - 1, grid.size)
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

        if not any(isinstance(value, jax.core.Tracer) for value in (pressure, grid, opd)):
            host_grid = np.asarray(axis, dtype=self._dtype)
            if not (np.isfinite(host_grid).all() and (host_grid > 0).all() and (np.diff(host_grid) > 0).all()):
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
        if by_wavenumber:
            grid = _WavenumberGrid(grid)
        if scattering:
            w0, g0 = (jax.device_put(jnp.asarray(value, dtype=self._dtype), self._device)
                      for value in (clouds.w0, clouds.g0))
            return grid, (opd, w0, g0), patch
        return grid, opd, patch

    def _spectral_input(self, wavelength, value, name, lower, upper):
        values = jax.device_put(jnp.asarray(value, dtype=self._dtype), self._device)
        grid = None
        if wavelength is None:
            if values.ndim != 0:
                raise ValueError(f"{name} requires a wavelength grid for spectral values")
        else:
            grid = jax.device_put(jnp.asarray(wavelength, dtype=self._dtype), self._device)
            if grid.ndim != 1 or grid.size == 0 or values.shape != grid.shape:
                raise ValueError(f"{name} requires matching nonempty one-dimensional arrays")
            if not isinstance(grid, jax.core.Tracer):
                host_grid = np.asarray(grid)
                if not (np.isfinite(host_grid).all() and (host_grid > 0).all()
                        and (np.diff(host_grid) > 0).all()):
                    raise ValueError(f"{name} wavelengths must be finite, positive, and increasing")
        if not isinstance(values, jax.core.Tracer):
            host_values = np.asarray(values)
            if not (np.isfinite(host_values).all() and (host_values >= lower).all()
                    and (host_values <= upper).all()):
                raise ValueError(f"{name} values must be finite and within [{lower}, {upper}]")
        return grid, values

    def _stellar_input(self, star, spectrum):
        if star is not None and not isinstance(star, Star):
            raise TypeError("star must be a Star object")
        if spectrum is None:
            return None
        if not isinstance(spectrum, StellarSpectrum):
            raise TypeError("stellar_spectrum must be a StellarSpectrum object")
        if star is None or spectrum.wavelength is None:
            raise ValueError("stellar flux ratios require a Star and a spectral wavelength grid")
        _, radius = self._spectral_input(None, star.radius, "stellar radius", np.finfo(self._dtype).tiny, np.inf)
        grid, flux = self._spectral_input(spectrum.wavelength, spectrum.flux, "stellar spectrum",
                                          np.finfo(self._dtype).tiny, np.inf)
        return radius * _R_SUN_CGS, grid, flux


__all__ = [
    "Atmosphere", "Clouds", "Phase", "Planet", "Radtran", "ReflectedSettings", "ReflectedSpectrum",
    "Star", "StellarSpectrum", "Surface", "ThermalSpectrum", "TransmissionSpectrum",
]
