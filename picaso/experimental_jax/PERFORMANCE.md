# Choosing a JAX execution configuration

Start with one `Radtran` instance per opacity selection. Reuse it across
atmospheres. Benchmark the solver, batch size, precision and gradient you
will actually use. A setting that speeds up a single spectrum can slow
down a batched likelihood or require more memory in reverse mode.

## Where memory goes

**Resident tables** live on the selected device for the life of the model.
Use the grid lengths and the number of selected wavelength samples `W`
to estimate the molecular and continuum arrays in bytes.

```text
W × bytes_per_entry × (line_tables × pressures × temperatures
                       + continuum_tables × continuum_temperatures)
```

Use 2 bytes for `log10_uint16` and 4 for `log10_float32`, even for a float64
solve. Interpolation uses the solve precision. For example, six line tables
on a 19 × 34 grid and nine continuum tables with 149 temperatures at
16,384 wavelengths require about 163 MiB in uint16 or 326 MiB in float32.

The model also stores Rayleigh cross sections and grids. Budget
additional host memory while loading and transferring data.
If setup runs out of memory, narrow `wavelength_range`,
select fewer species if physically appropriate, or use CPU streaming.
Reducing `tile_size` only affects the work after setup.

**CPU streaming** reads from a fixed, read-only file. For `L` atmospheric
layers and a tile of width `T`, the packed callback arrays use the same
formula with three substitutions.

- Replace `W` with `T`.
- Replace `pressures × temperatures` with `min(4 × L, pressures × temperatures)`.
- Replace `continuum_temperatures` with `min(2 × L, continuum_temperatures)`.

These are buffer sizes for one atmosphere. Only the distinct rows needed
for interpolation are read. A reverse pass can reread them. HDF5 buffers,
callback transfers, solver intermediates and the returned spectrum also
consume memory. Keep the source file accessible throughout execution.

For repeated streamed calculations, optionally keep the selected datasets
open around the loop. This lets HDF5 reuse cached chunks across tiles and
calls, especially when tiles cross chunk boundaries. It can increase host
memory by up to the HDF5 raw chunk cache capacity **per dataset**, plus
metadata. This capacity depends on the installed HDF5 library.

```python
import jax

with model.open_opacities():
    for params in proposals:
        result = evaluate(params)
        jax.block_until_ready(result)
```

Here `evaluate` uses the same model on every call. Outside the block,
streamed calls open and close the file for each tile. The context has no
effect on a resident model.

## What to tune

- Start with `tile_size="recommended"` on the spectrum method. This caps
  resident CPU tiles at 4,096 wavelengths and GPU tiles at 16,384.
  Streaming uses the common HDF5 wavelength chunk width when available,
  otherwise 4,096. Try smaller tiles when a solve runs out of memory.
  Larger resident tiles can reduce loop overhead.
- On GPU, compare a single call with `jax.vmap` over small batches sharing
  the same model. Track spectra per second as well as time per batch.
  Reduce the batch size if gradients exceed the device memory budget.
- For reflected light, `angle_group=1` processes one ray at a time.
  Try larger groups for more parallelism. This keeps the same angular
  quadrature. Check memory again when increasing the group size.
- On CPU, compare the default `cpu_opacity_unroll=1` with a small integer
  or `"full"` at model construction. Unrolling can increase compilation
  time and memory, especially with many species.
- Check float32 spectra and gradients against float64 for the quantity of
  interest. Enable float64 with `JAX_ENABLE_X64=1` before starting Python.

## Timing repeated calls

Keep model configuration and array shapes fixed. Close over the model
and static options in a function of the varying inputs. For example,
given a scalar `loss` and a parameter array `params`, measure a warmed
value and gradient as follows.

```python
import statistics
import time
import jax

evaluate = jax.jit(jax.value_and_grad(loss))
jax.block_until_ready(evaluate(params))
samples = []
for _ in range(10):
    start = time.perf_counter()
    jax.block_until_ready(evaluate(params))
    samples.append(time.perf_counter() - start)
print(statistics.median(samples))
```

Measure model setup and the first call separately. The first call can
include compilation and file reads. Repeated streamed calls can benefit
from the operating system's file cache. Synchronize every timed call so
the measurement includes device execution.
