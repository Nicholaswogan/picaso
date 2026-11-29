"""Host-side access to resampled HDF5 opacity tables."""

from pathlib import Path
from typing import NamedTuple

import h5py
import numpy as np

_CIA_CONVERSION = 1.385277e-39
_AVOGADRO = 6.02214076e23


class OpacityAxes(NamedTuple):
    pressure_log10: np.ndarray
    temperature: np.ndarray
    continuum_temperature: np.ndarray
    molecular_species: np.ndarray
    continuum_primary: np.ndarray
    continuum_secondary: np.ndarray


class OpacityTile(NamedTuple):
    molecular: np.ndarray
    continuum: np.ndarray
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


class _Table(NamedTuple):
    name: str
    scale: float
    offset: float


def _describe_table(dataset, shape, storage, offset=0.0):
    if dataset.shape != shape:
        raise ValueError(f"{dataset.name} has shape {dataset.shape}; expected {shape}")
    if storage == "log10_uint16":
        low, high = float(dataset.attrs["y_min"]), float(dataset.attrs["y_max"])
        return _Table(dataset.name, (high - low) / np.iinfo(np.uint16).max, low + offset)
    return _Table(dataset.name, 1.0, offset)


def _read_table(file, table, source, destination, out):
    file[table.name].read_direct(out, source_sel=source, dest_sel=destination)
    decoded = out[destination]
    if table.scale != 1.0:
        decoded *= table.scale
    if table.offset:
        decoded += table.offset
    out[..., decoded.shape[-1]:] = -300.0


class ResampledOpacitySource:
    """Resolve the opacity datasets and read decoded wavelength intervals."""

    def __init__(self, filename, species, wavelength_range, include_rayleigh):
        self.filename = Path(filename).resolve()
        with self.open() as file:
            header = file["header"]
            if header["opacity_type"].asstr()[()] != "molecular+continuum":
                raise ValueError("JAX transit requires a resampled opacity file")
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

            molecular_shape = (pressure.size, temperature.size, wavelength.size)
            continuum_shape = (continuum_temperature.size, wavelength.size)
            self._molecular = []
            molecular_species = []
            molecular_group = file["molecular"]
            for i, name in enumerate(species):
                if name in molecular_group:
                    self._molecular.append(_describe_table(molecular_group[name], molecular_shape, storage))
                    molecular_species.append(i)

            self._continuum = []
            primary_species, secondary_species = [], []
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
                self._continuum.append(_describe_table(dataset, continuum_shape, storage, offset))
                primary_species.append(species_index[primary])
                secondary_species.append(species_index.get(secondary, -1))

        self._start = start
        self.wavelength = wavelength[start:stop].copy()
        self._nspecies = len(species)
        self._rayleigh_species = []
        if include_rayleigh:
            from ..experimental.rayleigh import RAYLEIGH_MOLECULES, compute_sigma

            self._rayleigh_species = [(i, name) for i, name in enumerate(species)
                                      if name in RAYLEIGH_MOLECULES]
            self._rayleigh_sigma = compute_sigma

        self.axes = OpacityAxes(
            np.log10(pressure), temperature, continuum_temperature,
            np.asarray(molecular_species, dtype=np.int32),
            np.asarray(primary_species, dtype=np.int32),
            np.asarray(secondary_species, dtype=np.int32),
        )

    def open(self):
        return h5py.File(self.filename, "r")

    def allocate(self, width):
        return OpacityTile(
            np.empty((len(self._molecular), self.axes.pressure_log10.size,
                      self.axes.temperature.size, width)),
            np.empty((len(self._continuum), self.axes.continuum_temperature.size, width)),
            np.empty((self._nspecies, width)),
        )

    def read(self, file, start, out):
        """Fill one buffer and return its valid wavelength count."""
        count = min(out.rayleigh.shape[-1], self.wavelength.size - start)
        source = np.s_[..., self._start + start:self._start + start + count]
        destination = np.s_[..., :count]
        for table, values in zip(self._molecular, out.molecular):
            _read_table(file, table, source, destination, values)
        for table, values in zip(self._continuum, out.continuum):
            _read_table(file, table, source, destination, values)
        out.rayleigh.fill(0.0)
        for i, name in self._rayleigh_species:
            self._rayleigh_sigma(name, self.wavelength[start:start + count], out.rayleigh[i, :count])
            out.rayleigh[i, :count] /= _AVOGADRO
        return count
