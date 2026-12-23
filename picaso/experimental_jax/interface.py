"""Run single-atmosphere PICASO spectra with the experimental JAX solvers.

Install PICASO and JAX and configure PICASO reference data. Set
``JAX_ENABLE_X64=1`` before starting Python for the default float64 mode.
For example, with a pandas profile containing pressure in bar, temperature
in kelvin and gas volume mixing ratios, and a local stellar spectrum::

    import astropy.units as u
    import picaso.justdoit as jdi
    from picaso.experimental_jax import interface

    case = jdi.inputs()
    case.gravity(radius=1, radius_unit=u.R_earth, mass=1, mass_unit=u.M_earth)
    case.atmosphere(df=profile)
    case.approx(raman="none")
    case.phase_angle(0)
    with interface.opannection(filename_db="opacities.h5") as opacity:
        case.star(opacity, filename="star.txt", w_unit="um", f_unit="erg / (s cm3)",
                  radius=1, radius_unit=u.R_sun, semi_major=1, semi_major_unit=u.au)
        transit = case.spectrum(opacity, calculation="transmission")
        light = case.spectrum(opacity, calculation="reflected+thermal")

All spectra are NumPy arrays in increasing ``wavenumber`` (cm^-1) order.
Transmission returns ``transit_depth``. Thermal emission returns ``thermal``,
``thermal_unit``, ``effective_temperature`` and ``fpfs_thermal``. Reflected light
returns ``albedo``, ``flux_weighted_geometric_albedo`` and ``fpfs_reflected``.
Unavailable ratios are lists of messages, as in PICASO. Combined spectra
include ``fpfs_total`` when both ratios are available.

Use the default phase_angle(0) for thermal emission. Reflected light also
accepts general phase angles with both quadrature counts at least two.
The adapter uses the bundle's effective Raman setting (none or Pollack).
Use Radtran directly for gradients, batching and JAX arrays.
"""

import warnings

import h5py
import numpy as np

from .. import justdoit as jdi
from ..atmsetup import is_gas_species, normalize_exclude_mol
from ..opacity_hdf5 import OpacityFile
from .opacity_kernels import _WavenumberGrid
from . import (Atmosphere, Clouds, Phase, Planet, Radtran, ReflectedSettings, Star, Surface,
               _M_EARTH_CGS, _R_EARTH_CGS, _R_SUN_CGS)


def opannection(filename_db, *, wave_range=None, method="resampled", resample=1,
                query_method="linear", device="cpu", precision="float64", opacity_mode=None,
                tile_size="recommended"):
    """Connect a PICASO inputs.spectrum call to resampled JAX radiative transfer.

    Parameters
    ----------
    filename_db : str or path_like
        Path to a resampled PICASO HDF5 v2 opacity file.
    wave_range : pair of float or None, optional
        Wavelength limits in microns. PICASO excludes both endpoints.
        The default selects the full grid.
    method : {"resampled"}, optional
        Only resampled opacities are supported.
    resample : {1}, optional
        Use every sample in the selected range.
    query_method : {"linear"}, optional
        Interpolate log opacity in inverse temperature and, for molecular
        tables, log pressure.
    device : {"cpu", "gpu"}, optional
        Run on the CPU by default.
    precision : {"float64", "float32"}, optional
        The default requires JAX 64-bit mode.
    opacity_mode : {None, "streamed", "streamed_cached", "resident"}, optional
        CPU streams by default. Use "streamed_cached" to reuse HDF5
        chunk caches or "resident" to preload the selected tables.
        GPU execution selects and requires "resident".
    tile_size : int or "recommended", optional
        Wavelengths per tile. The default uses Radtran's recommended size.

    Returns
    -------
    connection : object
        Pass to ``case.star()`` and ``case.spectrum()``. The model is created
        on the first spectrum call and reused while the set of species
        is unchanged. Use ``close()`` or a context manager to release it.

    Notes
    -----
    When changing the opacity grid, rerun ``case.star()`` and set any
    wavelength-dependent surface reflectance on the new grid. PICASO
    stores the reflectance values without their original coordinates.
    """
    if method != "resampled" or resample != 1:
        raise ValueError("JAX requires method='resampled' and resample=1")
    if query_method != "linear":
        raise ValueError("JAX requires query_method='linear' for both opacity tables")
    if not h5py.is_hdf5(filename_db):
        raise ValueError("filename_db must be a resampled HDF5 v2 file")
    with OpacityFile(filename_db, wave_range) as tables:
        return _Connection(tables, tile_size, device=device, precision=precision,
                           opacity_mode=opacity_mode)


class _Connection:
    def __init__(self, tables, tile_size, **options):
        # star() and spectrum() use the PICASO grid before dispatch.
        self.wno = tables.wno
        self.nwno = self.wno.size
        self._path = tables.path
        self._wavelength = tables.wave[::-1]
        self._options = options
        self._tile_size = tile_size
        self._model = None

    def close(self):
        """Drop the current model. The next spectrum builds a fresh one."""
        if self._model is not None:
            self._model.close()
            self._model = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def compute_stellar_shits(self, *args):
        # This spelling is part of the existing inputs.star() call.
        raise ValueError("JAX does not support full Raman shifts. Set raman='none' or 'pollack' before star()")

    def _get_model(self, species):
        if self._model is not None and set(species) != set(self._model.species):
            self.close()
        if self._model is None:
            # Native bounds are inclusive. Use the actual first and last samples.
            bounds = self._wavelength[0], self._wavelength[-1]
            self._model = Radtran(self._path, species, wavelength_range=bounds, **self._options)
        return self._model

    def _picaso_spectrum(self, bundle, *, dimension, calculation, full_output, plot_opacity, as_dict):
        inputs = bundle.inputs
        _validate(inputs, dimension, full_output, plot_opacity, as_dict)
        requested = {name.strip() for name in calculation.split("+")}
        if not requested <= {"transmission", "thermal", "reflected"}:
            raise ValueError("Use transmission, thermal, reflected or a '+' combination")

        planet = _planet(inputs["planet"])
        star = inputs["star"]
        radius = star.get("radius")
        if "transmission" in requested and not _positive(radius):
            raise ValueError("Transmission requires a positive stellar radius from star()")
        scattering = bool(requested & {"thermal", "reflected"})
        if scattering:
            phase = _phase(inputs, requested)
            surface = _surface(inputs, self._wavelength)
            if radius != "nostar":
                if not np.array_equal(star.get("wno"), self.wno):
                    raise ValueError("Run star() with this opacity grid before computing a spectrum")
                if star.get("flux_unit") == "ergs cm^{-2} s^{-1}":
                    raise ValueError("Rerun star() with integrated_energy=False")
        if "reflected" in requested:
            if radius == "nostar":
                raise ValueError("Reflected light requires star()")
            settings = _reflected_settings(inputs["approx"]["rt_params"])

        profile = inputs["atmosphere"]["profile"]
        species = _species(profile)
        model = self._get_model(species)
        atmosphere = _atmosphere(profile, model.species, inputs["approx"]["p_reference"])
        clouds = _clouds(inputs["clouds"], atmosphere.pressures, scattering)
        exclusions = normalize_exclude_mol(inputs["atmosphere"]["exclude_mol"])
        exclude_mol = {name: [kind for kind, flag in flags.items() if flag]
                       for name, flags in exclusions.items() if any(flags.values())}
        options = dict(clouds=clouds, exclude_mol=exclude_mol or None, tile_size=self._tile_size)
        result = {"wavenumber": self.wno.copy()}
        if "transmission" in requested:
            transit = model.transmission_spectrum(atmosphere, planet, star=Star(radius / _R_SUN_CGS),
                                                  **options)
            depth = np.asarray(transit.transit_depth)[::-1].copy()
            tlse = star.get("tlse")
            if tlse is not None:
                depth *= np.interp(self.wno, tlse["wno"], tlse["epsilon"])
            result["transit_depth"] = depth
        if "thermal" in requested:
            thermal = model.thermal_spectrum(atmosphere, planet, surface=surface, **options)
            _thermal_outputs(result, thermal.flux, inputs)
        if "reflected" in requested:
            reflected = model.reflected_spectrum(atmosphere, planet, surface=surface, phase=phase,
                                                 settings=settings, **options)
            _reflected_outputs(result, reflected.albedo, inputs)
        if all(isinstance(result.get(key), np.ndarray) for key in ("fpfs_thermal", "fpfs_reflected")):
            result["fpfs_total"] = result["fpfs_thermal"] + result["fpfs_reflected"]
        return result


def _positive(value):
    return value is not None and value != "nostar" and np.isfinite(value) and value > 0


def _phase(inputs, requested):
    # A symmetry-reduced PICASO geometry stores the original counts separately.
    angle = inputs.get("phase_angle")
    if angle is None or np.ndim(angle) != 0:
        raise ValueError("Supply one phase with phase_angle() for a 1D spectrum")
    geometry = inputs["disco"]
    geometry = geometry.get("full_geometry", geometry)
    ng, nt = geometry["num_gangle"], geometry["num_tangle"]
    if angle == 0 and (ng, nt) == (5, 1):
        return None
    if "thermal" in requested:
        raise ValueError("JAX thermal emission requires the default phase_angle(0) quadrature")
    if ng < 2 or nt < 2:
        raise ValueError("Use phase_angle(0) or a reflected grid with num_gangle and num_tangle >= 2")
    return Phase(angle, ng, nt)


def _surface(inputs, wavelength):
    hard = bool(inputs.get("hard_surface", False))
    reflectance = np.asarray(inputs.get("surface_reflect", 0.))
    if reflectance.ndim == 0:
        return Surface(hard, reflectance)
    # PICASO expands even a constant reflectance on the previous opacity grid.
    if reflectance.ndim == 1 and reflectance.size and np.all(reflectance == reflectance[0]):
        return Surface(hard, reflectance[0])
    if reflectance.shape != wavelength.shape:
        raise ValueError("Set surface_reflect on the selected opacity grid")
    return Surface(hard, reflectance[::-1], wavelength)


def _reflected_settings(params):
    common, toon = params["common"], params["toon"]
    tthg = common["TTHG_params"]
    a, b, c = tthg["fraction"]
    return ReflectedSettings(
        single_phase=jdi.single_phase_options(False)[toon["single_phase"]],
        multi_phase=jdi.multi_phase_options(False)[toon["multi_phase"]],
        toon_coefficients=jdi.toon_phase_coefficients(False)[toon["toon_coefficients"]],
        delta_eddington=common["delta_eddington"],
        frac_a=a, frac_b=b, frac_c=c, constant_back=tthg["constant_back"],
        constant_forward=tthg["constant_forward"], raman=jdi.raman_options()[common["raman"]],
    )


def _thermal_outputs(result, flux, inputs):
    # Use the already binned stellar flux and CGS radii from star() and gravity().
    star = inputs["star"]
    thermal = np.asarray(flux)[::-1].copy()
    result["thermal"] = thermal
    result["thermal_unit"] = "erg/s/(cm^2)/(cm)"
    integral = jdi._trapz(thermal[::-1], x=1 / result["wavenumber"][::-1])
    result["effective_temperature"] = (integral / jdi.SIGMA_SB)**0.25
    if star["radius"] == "nostar":
        result["fpfs_thermal"] = ["No star mode for Brown Dwarfs was used"]
    elif _positive(star["radius"]):
        ratio = inputs["planet"]["radius"] / star["radius"]
        result["fpfs_thermal"] = thermal / star["flux"] * ratio**2
    else:
        result["fpfs_thermal"] = ["Stellar radius not supplied. Add radius to star()."]


def _reflected_outputs(result, albedo, inputs):
    star = inputs["star"]
    result["albedo"] = np.asarray(albedo)[::-1].copy()
    result["flux_weighted_geometric_albedo"] = jdi._flux_weighted_albedo(
        result["wavenumber"], result["albedo"], star["flux"])
    if _positive(star["semi_major"]):
        ratio = inputs["planet"]["radius"] / star["semi_major"]
        result["fpfs_reflected"] = result["albedo"] * ratio**2
    else:
        result["fpfs_reflected"] = ["Semi-major axis not supplied. Add semi_major to star()."]


def _validate(inputs, dimension, full_output, plot_opacity, as_dict):
    if dimension != "1d":
        raise ValueError("JAX requires dimension='1d'")
    if "climate" in inputs["calculation"]:
        raise ValueError("JAX supports spectra only. Disable climate mode")
    if full_output or plot_opacity or not as_dict:
        raise ValueError("JAX requires full_output=False, plot_opacity=False and as_dict=True")
    approx = inputs["approx"]
    if approx.get("get_lvl_flux") or approx.get("integrated_energy"):
        raise ValueError("JAX requires get_lvl_flux=False and integrated_energy=False")
    if approx["rt_method"] != "toon" or approx["rt_params"]["common"]["stream"] != 2:
        raise ValueError("JAX requires rt_method='toon' and stream=2")
    if jdi.raman_options()[approx["rt_params"]["common"]["raman"]] not in ("none", "pollack"):
        raise ValueError("JAX requires raman='none' or 'pollack'")
    if inputs.get("test_mode"):
        raise ValueError("JAX does not support test_mode")


def _planet(planet):
    values = np.array([planet["radius"], planet["mass"]], dtype=float)
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("JAX requires positive radius and mass in gravity(). Gravity alone is insufficient")
    return Planet(values[0] / _R_EARTH_CGS, values[1] / _M_EARTH_CGS)


def _species(profile):
    if profile is None or not hasattr(profile, "columns"):
        raise ValueError("Supply a 1D atmosphere with pressure, temperature and gas abundances")
    names = []
    for name in profile.columns:
        if name in ("pressure", "temperature", "kz", "mmw", "index"):
            continue
        if is_gas_species(name):
            names.append(name)
        else:
            warnings.warn(f"Ignoring non-gas atmosphere column {name!r}", stacklevel=3)
    if not names or not profile.columns.is_unique:
        raise ValueError("Supply at least one gas species and unique atmosphere column names")
    return names


def _atmosphere(profile, species, reference):
    p = profile["pressure"].to_numpy(dtype=float)
    t = profile["temperature"].to_numpy(dtype=float)
    mixing = np.stack([profile[name].to_numpy(dtype=float) for name in species])
    if p.size < 2 or not np.isfinite(p).all() or np.any(p <= 0) or np.any(np.diff(p) <= 0):
        raise ValueError("JAX requires at least two positive, increasing pressure levels")
    if not np.isfinite(t).all() or np.any(t <= 0):
        raise ValueError("Atmospheric temperatures must be positive and finite")
    if not np.isfinite(mixing).all() or np.any(mixing < 0) or np.any(mixing.sum(axis=0) <= 0):
        raise ValueError("Gas mixing ratios must be finite and nonnegative with positive sums")
    if not np.isfinite(reference) or reference <= 0:
        raise ValueError("p_reference must be positive and finite")
    return Atmosphere(p, t, mixing, reference)


def _clouds(config, pressure, scattering):
    profile = config["profile"]
    if profile is None:
        if config.get("do_holes"):
            raise ValueError("do_holes requires a cloud profile")
        return None

    grid = np.asarray(config["wavenumber"])
    layers = np.sqrt(pressure[:-1] * pressure[1:])
    shape = layers.size, grid.size
    if grid.ndim != 1 or not grid.size or not np.all(np.diff(grid) > 0):
        raise ValueError("Cloud wavenumbers must be increasing")
    if "wavenumber" in profile and not np.all(np.asarray(profile["wavenumber"]).reshape(shape) == grid):
        raise ValueError("Each layer must use the same cloud wavenumbers")
    if "pressure" in profile and not np.allclose(
            np.asarray(profile["pressure"]).reshape(shape), layers[:, None], rtol=1e-6, atol=0):
        raise ValueError("Cloud pressures must match the atmospheric layer pressures")

    def field(name):
        return np.asarray(profile[name], dtype=float).reshape(shape)

    patch = {}
    if config.get("do_holes"):
        patch = dict(hole_fraction=config["fhole"], hole_opacity_scale=config["fthin_cld"])
    # Keep the original layer-by-cloud grid. Interpolate in wavenumber a
    # tile at a time, without allocating full-resolution cloud matrices.
    return Clouds(_WavenumberGrid(grid), layers, field("opd"),
                  field("w0") if scattering else None, field("g0") if scattering else None, **patch)
