"""Host-side access to resampled HDF5 opacity tables."""

from contextlib import nullcontext
from pathlib import Path
from typing import NamedTuple

import h5py
import numpy as np

from ..opacity_hdf5 import OpacityFile

_OPACITY_TYPES = ("line", "continuum", "rayleigh")


class OpacityAxes(NamedTuple):
    pressure_log10: np.ndarray
    temperature: np.ndarray
    continuum_temperature: np.ndarray
    molecular_species: np.ndarray
    continuum_primary: np.ndarray
    continuum_secondary: np.ndarray
    continuum_free_free: np.ndarray


class OpacityTables(NamedTuple):
    molecular: np.ndarray
    continuum: np.ndarray


class OpacityMask(NamedTuple):
    line: np.ndarray
    continuum: np.ndarray
    rayleigh: np.ndarray


def opacity_mask(species, exclude_mol):
    if exclude_mol is None:
        return None
    if isinstance(exclude_mol, str):
        exclude_mol = {exclude_mol: "all"}
    elif isinstance(exclude_mol, (list, tuple, set)):
        if not all(isinstance(name, str) for name in exclude_mol):
            raise ValueError("exclude_mol species names must be strings")
        exclude_mol = dict.fromkeys(exclude_mol, "all")
    elif not isinstance(exclude_mol, dict):
        raise ValueError("exclude_mol must be a species name, a collection of names, or a dict")

    excluded = {kind: set() for kind in _OPACITY_TYPES}
    for name, kinds in exclude_mol.items():
        if not isinstance(name, str):
            raise ValueError("exclude_mol species names must be strings")
        if isinstance(kinds, str):
            kinds = (kinds,)
        if not isinstance(kinds, (list, tuple, set)) or not kinds:
            raise ValueError("exclude_mol dict values must specify one or more opacity types")
        for kind in kinds:
            if not isinstance(kind, str) or (kind not in excluded and kind != "all"):
                raise ValueError("exclude_mol opacity types must be 'line', 'continuum', 'rayleigh', or 'all'")
            if kind == "all":
                for names in excluded.values():
                    names.add(name)
            else:
                excluded[kind].add(name)

    return OpacityMask(*(np.array([name not in excluded[kind] for name in species])
                         for kind in _OPACITY_TYPES))


def _encoding(dataset):
    """Map uint16 codes directly to natural log CGS coefficients."""
    low, high = dataset.attrs["log10_min"], dataset.attrs["log10_max"]
    return (high - low) / 65535.0, low


def _pad_table(values, count):
    values[..., count:] = 0 if values.dtype == np.uint16 else -300.0


def _read_packed_tables(file, tables, out, rows, start, count):
    if not tables:
        return

    first = file[tables[0]]
    source = first.id.get_space()
    indices = tuple(zip(*np.unravel_index(rows, first.shape[:-1])))
    destination = h5py.h5s.create_simple((out.shape[-1],))
    destination.select_hyperslab((0,), (count,))
    block = (1,) * (first.ndim - 1) + (count,)
    # Read each contiguous wavelength interval directly into its packed row.
    # A union of disjoint rows can be much slower on chunked datasets.
    for table, values in zip(tables, out):
        dataset = file[table]
        for index, row in zip(indices, values):
            source.select_hyperslab((*index, start), block)
            dataset.id.read(destination, source, row)
        _pad_table(values[:rows.size], count)


class ResampledOpacitySource:
    """Read increasing-wavelength tiles, retaining the storage dtype until interpolation."""

    def __init__(self, filename, species, wavelength_range):
        self.filename = Path(filename).resolve()
        self._datasets = None
        # Share schema validation and process metadata with core PICASO.
        # Core exposes increasing wavenumber. JAX keeps the on-disk order.
        with OpacityFile(self.filename) as opacity:
            wavelength = opacity.wave[::-1]
            pressure = opacity.pressure
            temperature = opacity.temperature
            continuum_temperature = opacity.continuum_temperatures
            self._molecular = []
            molecular_species = []
            for i, name in enumerate(species):
                if name in opacity.molecules:
                    self._molecular.append(f"molecular/{name}")
                    molecular_species.append(i)

            self._continuum = []
            primary_species, secondary_species, free_free = [], [], []
            species_index = {name: i for i, name in enumerate(species)}
            for name, primary, secondary in opacity.continuum.values():
                if primary not in species_index or (secondary is not None and secondary not in species_index):
                    continue
                self._continuum.append(f"continuum/{name}")
                free_free.append(name in ('H-ff', 'H2-'))
                primary_species.append(species_index[primary])
                secondary_species.append(species_index.get(secondary, -1))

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

        self.encoding = None
        self.opacity_dtype = np.float32
        with self.open() as file:
            groups = (self._molecular, self._continuum)
            chunks = {file[name].chunks for group in groups for name in group}
            widths = {chunk[-1] if chunk else None for chunk in chunks}
            self.wavelength_chunk_size = widths.pop() if len(widths) == 1 else None
            if file["header/storage_format"].asstr()[()] == "log10_uint16":
                self.opacity_dtype = np.uint16
                self.encoding = tuple(
                    np.log(10.0) * np.asarray([_encoding(file[name]) for name in group],
                                              dtype=np.float64).reshape(-1, 2)
                    for group in groups
                )

        self._start = start
        self.wavelength = wavelength[start:stop].copy()
        self.axes = OpacityAxes(
            np.log10(pressure), temperature, continuum_temperature,
            np.asarray(molecular_species, dtype=np.int32),
            np.asarray(primary_species, dtype=np.int32),
            np.asarray(secondary_species, dtype=np.int32),
            np.asarray(free_free, dtype=bool),
        )

    @property
    def continuum_processes(self):
        """Selected continuum dataset names in table order."""
        return tuple(path.removeprefix("continuum/") for path in self._continuum)

    def open(self):
        return h5py.File(self.filename, "r")

    def open_tile(self):
        datasets = self._datasets
        return self.open() if datasets is None else nullcontext(datasets)

    def cache_datasets(self):
        """Keep HDF5's per-dataset chunk caches alive across tile reads."""
        file = self.open()
        self._datasets = {key: file[key] for key in self._molecular + self._continuum}

    def close(self):
        # h5py closes the file when the last dataset is released. A callback
        # already reading a tile can safely finish using its own reference.
        self._datasets = None

    def allocate(self, width):
        return OpacityTables(
            np.empty((len(self._molecular), self.axes.pressure_log10.size,
                      self.axes.temperature.size, width), dtype=self.opacity_dtype),
            np.empty((len(self._continuum), self.axes.continuum_temperature.size, width),
                     dtype=self.opacity_dtype),
        )

    def packed_shapes(self, width, rows):
        """The fixed-size row selections already bound the callback buffers."""
        molecular, continuum = rows
        return ((len(self._molecular), molecular.size, width),
                (len(self._continuum), continuum.size, width))

    def read(self, file, start, out):
        """Fill one buffer and return its valid wavelength count."""
        count = min(out.molecular.shape[-1], self.wavelength.size - start)
        source = np.s_[..., self._start + start:self._start + start + count]
        destination = np.s_[..., :count]
        for tables, arrays in ((self._molecular, out.molecular), (self._continuum, out.continuum)):
            for table, values in zip(tables, arrays):
                file[table].read_direct(values, source_sel=source, dest_sel=destination)
                _pad_table(values, count)
        return count

    def read_packed(self, file, start, out, rows):
        count = min(out.molecular.shape[-1], self.wavelength.size - start)
        _read_packed_tables(file, self._molecular, out.molecular, rows[0], self._start + start, count)
        _read_packed_tables(file, self._continuum, out.continuum, rows[1], self._start + start, count)
        return count
