"""Host-side setup for resident resampled opacity tables."""

from typing import NamedTuple

import h5py
import numpy as np

_CIA_CONVERSION = 1.385277e-39
_AVOGADRO = 6.02214076e23


class OpacityGrid(NamedTuple):
    pressure_log10: np.ndarray
    temperature: np.ndarray
    continuum_temperature: np.ndarray
    molecular: np.ndarray
    molecular_species: np.ndarray
    continuum: np.ndarray
    continuum_primary: np.ndarray
    continuum_secondary: np.ndarray
    rayleigh: np.ndarray


def _axis(header, name, *, allow_empty=False):
    values = np.asarray(header[name], dtype=np.float64)
    if (values.ndim != 1 or (not values.size and not allow_empty)
            or not np.all(np.isfinite(values)) or np.any(np.diff(values) <= 0)
            or np.any(values <= 0)):
        raise ValueError(f"header/{name} must be a finite, strictly increasing positive grid")
    return values


def _text(value):
    return value.decode() if isinstance(value, bytes) else value


def _read_table(dataset, shape, selection, out, storage, offset=0.0):
    if dataset.shape != shape:
        raise ValueError(f"{dataset.name} has shape {dataset.shape}; expected {shape}")
    raw = dataset[..., selection]
    decoded = out[..., :raw.shape[-1]]
    if storage == "log10_uint16":
        low, high = float(dataset.attrs["y_min"]), float(dataset.attrs["y_max"])
        decoded[:] = raw
        decoded *= (high - low) / np.iinfo(np.uint16).max
        decoded += low
    else:
        decoded[:] = raw
    decoded += offset
    out[..., raw.shape[-1]:] = -300.0


def load_resampled(filename, species, wavelength_range, tile_size, include_rayleigh):
    """Load selected species and wavelengths into a common padded layout."""
    with h5py.File(filename, "r") as file:
        header = file["header"]
        if header["opacity_type"].asstr()[()] != "molecular+continuum":
            raise ValueError("resident JAX transit requires a resampled opacity file")
        storage = header["storage_format"].asstr()[()]
        if storage not in {"log10_uint16", "log10_float32"}:
            raise ValueError(f"unsupported opacity storage format {storage!r}")

        for name, units in (
            ("pressure_unit", {"bar", "bars"}),
            ("temperature_unit", {"k", "kelvin", "kelvins"}),
            ("wavelength_unit", {"micron", "microns", "um", "μm", "micrometer",
                                 "micrometers", "micrometre", "micrometres"}),
        ):
            if name in header and header[name].asstr()[()].strip().casefold() not in units:
                raise ValueError(f"{filename}: incompatible header/{name}; expected one of {sorted(units)}")
        if "molecular_unit" in header and header["molecular_unit"].asstr()[()] != "cm2/molecule":
            raise ValueError(f"{filename}: molecular opacity must use cm2/molecule")

        wavelength = _axis(header, "wavelength")
        pressure = _axis(header, "pressure")
        temperature = _axis(header, "temperature")
        continuum_temperature = _axis(header, "continuum_temperatures", allow_empty=True)
        if wavelength_range is None:
            start, stop = 0, wavelength.size
        else:
            lower, upper = wavelength_range
            if not np.isfinite([lower, upper]).all() or lower > upper:
                raise ValueError("wavelength_range must contain ordered finite limits")
            start = np.searchsorted(wavelength, lower, side="left")
            stop = np.searchsorted(wavelength, upper, side="right")
            if start == stop:
                raise ValueError("wavelength_range selects no wavelengths")

        selection = slice(start, stop)
        tile_size = min(tile_size, stop - start)
        width = ((stop - start + tile_size - 1) // tile_size) * tile_size
        molecular_shape = (pressure.size, temperature.size, wavelength.size)
        continuum_shape = (continuum_temperature.size, wavelength.size)
        molecular_group = file["molecular"]
        molecular_species = [i for i, name in enumerate(species) if name in molecular_group]
        molecular_tables = np.empty((len(molecular_species), *molecular_shape[:-1], width))
        for dest, i in zip(molecular_tables, molecular_species):
            _read_table(molecular_group[species[i]], molecular_shape, selection, dest, storage)

        continuum_tables, primary_species, secondary_species = [], [], []
        species_index = {name: i for i, name in enumerate(species)}
        for dataset in file["continuum"].values():
            attrs = dataset.attrs
            primary = _text(attrs["primary_species"])
            if primary not in species_index:
                continue
            kind = _text(attrs["continuum_type"])
            unit = _text(attrs["opacity_unit"])
            if kind == "cia":
                secondary = _text(attrs["secondary_species"])
                if secondary not in species_index:
                    continue
                expected_unit, offset = "cm-1 amagat-2", np.log10(_CIA_CONVERSION)
            elif kind == "cross_section":
                secondary = None
                expected_unit, offset = "cm2/molecule", 0.0
            else:
                raise ValueError(f"{dataset.name}: unsupported continuum type {kind!r}")
            if unit != expected_unit or continuum_temperature.size == 0:
                raise ValueError(f"{dataset.name}: expected {expected_unit} and a continuum temperature grid")
            table = np.empty((continuum_temperature.size, width))
            _read_table(dataset, continuum_shape, selection, table, storage, offset)
            continuum_tables.append(table)
            primary_species.append(species_index[primary])
            secondary_species.append(species_index.get(secondary, -1))

    wavelength = wavelength[selection].copy()
    rayleigh = np.zeros((len(species), width), dtype=np.float64)
    if include_rayleigh:
        # The coefficients depend only on the fixed wavelength and species grids.
        from ..experimental.rayleigh import RAYLEIGH_MOLECULES, compute_sigma

        for i, name in enumerate(species):
            if name in RAYLEIGH_MOLECULES:
                compute_sigma(name, wavelength, rayleigh[i, :wavelength.size])
        rayleigh /= _AVOGADRO

    return wavelength, OpacityGrid(
        np.log10(pressure), temperature, continuum_temperature,
        molecular_tables,
        np.asarray(molecular_species, dtype=np.int32),
        np.asarray(continuum_tables).reshape((len(continuum_tables), continuum_temperature.size, width)),
        np.asarray(primary_species, dtype=np.int32),
        np.asarray(secondary_species, dtype=np.int32), rayleigh,
    )
