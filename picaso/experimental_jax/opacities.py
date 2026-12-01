"""Host-side access to resampled HDF5 opacity tables."""

from pathlib import Path
from typing import NamedTuple

import h5py
import numpy as np

_CIA_CONVERSION = 1.385277e-39
_OPACITY_TYPES = ("line", "continuum", "rayleigh")


class OpacityAxes(NamedTuple):
    pressure_log10: np.ndarray
    temperature: np.ndarray
    continuum_temperature: np.ndarray
    molecular_species: np.ndarray
    continuum_primary: np.ndarray
    continuum_secondary: np.ndarray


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


def _compact_rows(rows, *weights):
    """Return sorted source rows and the corresponding packed interpolation indices."""
    rows = np.asarray(rows)
    for axis, weight in enumerate(weights):
        # At a grid endpoint, both indices can refer to the sole contributing row.
        weight = np.asarray(weight)
        low, high = np.moveaxis(rows, axis, 0)
        rows = np.moveaxis(np.stack((np.where(weight == 1.0, high, low),
                                     np.where(weight == 0.0, low, high))), 0, axis)
    source, packed = np.unique(rows, return_inverse=True)
    return source, packed.reshape(rows.shape).astype(np.int32)


def select_opacity_rows(interpolation):
    """Prepare the HDF5 row selection and remap interpolation once per atmosphere."""
    selected, packed = [], []
    for interp in interpolation:
        if interp is None:
            selected.append(np.empty(0, dtype=np.intp))
            packed.append(None)
        else:
            rows, *weights = interp
            source, indices = _compact_rows(rows, *weights)
            selected.append(source)
            packed.append((indices, *weights))
    return tuple(selected), tuple(packed)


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


def _finish_table_read(table, values, count):
    if values.dtype == np.uint16:
        values[..., count:] = 0
    else:
        decoded = values[..., :count]
        if table.scale != 1.0:
            decoded *= table.scale
        if table.offset:
            decoded += table.offset
        values[..., count:] = -300.0


def _read_packed_tables(file, tables, out, rows, start, count):
    if not tables:
        return

    first = file[tables[0].name]
    source = first.id.get_space()
    indices = tuple(zip(*np.unravel_index(rows, first.shape[:-1])))
    destination = h5py.h5s.create_simple((out.shape[-1],))
    destination.select_hyperslab((0,), (count,))
    block = (1,) * (first.ndim - 1) + (count,)
    # Read each contiguous wavelength interval directly into its packed row.
    # A union of disjoint rows can be much slower on chunked datasets.
    for table, values in zip(tables, out):
        dataset = file[table.name]
        for index, row in zip(indices, values):
            source.select_hyperslab((*index, start), block)
            dataset.id.read(destination, source, row)
        _finish_table_read(table, values[:rows.size], count)


def _row_capacity(count, full_grid_size):
    # Bucket shapes to amortize JAX compilation across changing atmospheres.
    return min(1 << (count - 1).bit_length(), full_grid_size) if count else 0


class ResampledOpacitySource:
    """Resolve the opacity datasets and read decoded wavelength intervals."""

    def __init__(self, filename, species, wavelength_range):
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

            datasets = [file[table.name] for table in (*self._molecular, *self._continuum)]
            read_encoded = storage == "log10_uint16" and all(
                np.can_cast(dataset.dtype, np.uint16, casting="equiv") for dataset in datasets
            )
            chunks = {dataset.chunks[-1] if dataset.chunks is not None else None for dataset in datasets}
            self.wavelength_chunk_size = chunks.pop() if len(chunks) == 1 else None

        self._start = start
        self.wavelength = wavelength[start:stop].copy()
        self.encoding = None
        self._opacity_dtype = np.float64
        if read_encoded:
            self._opacity_dtype = np.uint16
            # Store the affine transform to natural log for the final exp.
            self.encoding = tuple(
                np.log(10.0) * np.array(
                    [(table.scale, table.offset) for table in tables], dtype=np.float64,
                ).reshape(-1, 2)
                for tables in (self._molecular, self._continuum)
            )
        self.axes = OpacityAxes(
            np.log10(pressure), temperature, continuum_temperature,
            np.asarray(molecular_species, dtype=np.int32),
            np.asarray(primary_species, dtype=np.int32),
            np.asarray(secondary_species, dtype=np.int32),
        )

    def open(self):
        return h5py.File(self.filename, "r")

    def allocate(self, width):
        return OpacityTables(
            np.empty((len(self._molecular), self.axes.pressure_log10.size,
                      self.axes.temperature.size, width), dtype=self._opacity_dtype),
            np.empty((len(self._continuum), self.axes.continuum_temperature.size, width),
                     dtype=self._opacity_dtype),
        )

    def allocate_packed(self, width, rows):
        molecular, continuum = rows
        return OpacityTables(
            np.zeros((len(self._molecular), _row_capacity(
                molecular.size, self.axes.pressure_log10.size * self.axes.temperature.size,
            ), width), dtype=self._opacity_dtype),
            np.zeros((len(self._continuum), _row_capacity(
                continuum.size, self.axes.continuum_temperature.size,
            ), width), dtype=self._opacity_dtype),
        )

    def read(self, file, start, out):
        """Fill one buffer and return its valid wavelength count."""
        count = min(out.molecular.shape[-1], self.wavelength.size - start)
        source = np.s_[..., self._start + start:self._start + start + count]
        destination = np.s_[..., :count]
        for tables, arrays in ((self._molecular, out.molecular), (self._continuum, out.continuum)):
            for table, values in zip(tables, arrays):
                file[table.name].read_direct(values, source_sel=source, dest_sel=destination)
                _finish_table_read(table, values, count)
        return count

    def read_packed(self, file, start, out, rows):
        count = min(out.molecular.shape[-1], self.wavelength.size - start)
        _read_packed_tables(file, self._molecular, out.molecular, rows[0], self._start + start, count)
        _read_packed_tables(file, self._continuum, out.continuum, rows[1], self._start + start, count)
        return count
