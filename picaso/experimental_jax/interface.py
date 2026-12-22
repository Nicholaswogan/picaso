"""Optional bridge from PICASO input bundles to the standalone JAX solvers."""

import warnings

import h5py
import numpy as np

from .. import justdoit as jdi
from ..atmsetup import is_gas_species, normalize_exclude_mol
from ..opacity_hdf5 import OpacityFile
from ..wavelength import regrid
from . import (Atmosphere, Clouds, Planet, Radtran, Star,
               _M_EARTH_CGS, _R_EARTH_CGS, _R_SUN_CGS)


def opannection(filename_db, *, wave_range=None, method="resampled", resample=1,
                query_method="linear", device="cpu", precision="float64", opacity_mode=None,
                tile_size="recommended"):
    """Connect a PICASO inputs.spectrum call to resampled JAX radiative transfer.

    Supply a v2 HDF5 file and optionally a PICASO wave_range in microns
    (exclusive endpoints). Both opacity tables use linear interpolation
    of log opacity. Device, precision, opacity_mode and tile_size follow
    Radtran. The model is created on the first spectrum call and reused
    while the set of atmospheric species is unchanged. Use close() or a
    context manager to release it.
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
        if calculation != "transmission":
            raise ValueError("JAX currently supports calculation='transmission'")

        planet = _planet(inputs["planet"])
        star = inputs["star"]
        radius = star.get("radius")
        if radius is None or radius == "nostar" or not np.isfinite(radius) or radius <= 0:
            raise ValueError("Transmission requires a positive stellar radius from star()")

        profile = inputs["atmosphere"]["profile"]
        species = _species(profile)
        model = self._get_model(species)
        atmosphere = _atmosphere(profile, model.species, inputs["approx"]["p_reference"])
        clouds = _clouds(inputs["clouds"], atmosphere.pressures, self.wno, self._wavelength)
        exclusions = normalize_exclude_mol(inputs["atmosphere"]["exclude_mol"])
        exclude_mol = {name: [kind for kind, flag in flags.items() if flag]
                       for name, flags in exclusions.items() if any(flags.values())}
        transit = model.transmission_spectrum(
            atmosphere, planet, star=Star(radius / _R_SUN_CGS), clouds=clouds,
            exclude_mol=exclude_mol or None, tile_size=self._tile_size,
        )
        depth = np.asarray(transit.transit_depth)[::-1].copy()
        tlse = star.get("tlse")
        if tlse is not None:
            depth *= np.interp(self.wno, tlse["wno"], tlse["epsilon"])
        return {"wavenumber": self.wno.copy(), "transit_depth": depth}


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
    mixing = profile[list(species)].to_numpy(dtype=float).T
    if p.size < 2 or not np.isfinite(p).all() or np.any(p <= 0) or np.any(np.diff(p) <= 0):
        raise ValueError("JAX requires at least two positive, increasing pressure levels")
    if not np.isfinite(t).all() or np.any(t <= 0):
        raise ValueError("Atmospheric temperatures must be positive and finite")
    if not np.isfinite(mixing).all() or np.any(mixing < 0) or np.any(mixing.sum(axis=0) <= 0):
        raise ValueError("Gas mixing ratios must be finite and nonnegative with positive sums")
    if not np.isfinite(reference) or reference <= 0:
        raise ValueError("p_reference must be positive and finite")
    return Atmosphere(p, t, mixing, reference)


def _clouds(config, pressure, wno, wavelength):
    profile = config["profile"]
    if profile is None:
        if config.get("do_holes"):
            raise ValueError("do_holes requires a cloud profile")
        return None

    grid = np.asarray(config["wavenumber"])
    layers = np.sqrt(pressure[:-1] * pressure[1:])
    if grid.ndim != 1 or not grid.size or not np.all(np.diff(grid) > 0):
        raise ValueError("Cloud wavenumbers must be increasing")
    if "pressure" in profile and not np.allclose(
            np.asarray(profile["pressure"]).reshape(layers.size, grid.size), layers[:, None], rtol=1e-6):
        raise ValueError("Cloud pressures must match the atmospheric layer pressures")

    def field(name):
        data = np.asarray(profile[name], dtype=float).reshape(layers.size, grid.size)
        # PICASO interpolates in wavenumber. Reversing first would instead
        # give native JAX's linear interpolation in wavelength.
        if not np.array_equal(grid, wno):
            data = regrid(data, grid, wno)
        return data[:, ::-1]

    patch = {}
    if config.get("do_holes"):
        patch = dict(hole_fraction=config["fhole"], hole_opacity_scale=config["fthin_cld"])
    return Clouds(wavelength, layers, field("opd"), field("w0"), field("g0"), **patch)
