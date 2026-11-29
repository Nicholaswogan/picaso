# Experimental JAX radiative transfer

## Goal and scope

Build a standalone, differentiable 1D radiative-transfer solver in
`picaso/experimental_jax/`. Start with transmission and use it to settle the
API, opacity access, batching, differentiation, and memory design before
porting thermal emission and reflected light.

Use the merged experimental Numba solver on `big_memory_fix` as the design
reference for the opacity formats, atmosphere preparation, numerical solvers,
and memory behavior. The JAX implementation is intended to replace that
experimental path once it reaches parity and meets the performance goals.
During development both implementations can be run side by side.
Three-dimensional RT and integration with the main PICASO interface are outside
this phase. Core PICASO remains a numerical reference for tests. Keep JAX an
optional dependency for existing PICASO users and keep standalone spectra
independent of the main PICASO reference-data directory.

| Target | First-phase behavior | Success criterion |
| --- | --- | --- |
| CPU | Float64. Resampled opacities can be streamed from HDF5 with an optional bounded cache or preloaded into RAM. Correlated-k opacities are resident. Single-core operation is the normal mode and benchmark baseline. | Warmed single-core performance is comparable to experimental Numba on matched cases. With streaming, peak memory and allocation churn are comparable to the Numba path, and working memory beyond inputs and the returned spectrum is bounded by tile size and cache budget on a normal laptop. |
| GPU | Resident opacities. Users can select float64 or float32. Parallel work spans wavelengths and batches of atmospheres or other model inputs. | Beat PLATON 7 on the same GPU in a matched transmission benchmark. Measure both single-spectrum latency and batched throughput, including the small batches a retrieval can request. |

Wavelength parallelism on multiple CPU cores is desirable. Evaluate it after
establishing the single-core baseline, using the same numerical kernels.

## Design

### Spectrum interface

- Provide a standalone `Radtran.spectrum`-style interface returning wavelengths
  and spectra on the selected grid. Batched spectra have leading batch axes and
  a final wavelength axis. A caller can define its own binning, likelihood, and
  inverse problem. In resident GPU mode the outputs stay on device unless the
  caller transfers them.
- Treat numeric model inputs, such as temperatures, abundances, and radii, as
  arrays. Keep the RT mode, species list, grid sizes, and file and device setup
  outside the differentiated inputs. Prepare wavelength-independent geometry
  and atmospheric quantities once per atmosphere or batch, inside the
  differentiable calculation wherever they depend on model inputs.
- In resident mode, expose a pure array computation through the spectrum API
  so callers can use `jax.jit`, `jax.vmap`, and autodiff. A gradient of a scalar
  likelihood should compose directly with the spectrum call. Pass resident table
  arrays as explicit operands to compiled code so large tables can be reused
  across calls.
- In streamed mode, keep HDF5 reads and cache management in the host driver.
  Each tile kernel is differentiable. Design and test a bounded-memory
  derivative for the full streamed spectrum before promising specific JAX
  transforms on that entry point. Evaluate a tilewise backward pass that
  rereads or recomputes per-tile state, and document the supported transforms
  and I/O tradeoffs. Define the gradient contract at interpolation knots,
  clipping boundaries, and correlated-k sorting ties as those paths land.

### Opacity access, tiling, and precision

- Accept the current experimental HDF5 formats, including axis units,
  wavelength grids, correlated-k bin edges, and quantization metadata. Keep
  file access, caching, and device placement outside the numerical kernel.
- Use wavelength tiles from the first CPU implementation. A resident caller
  slices the table and a streamed caller reads a tile into the same array
  layout. Keep compiled tile shapes stable with padding and a mask for the
  final partial tile. Keep interpolated opacities and RT temporaries bounded
  by tile size and batch size, even when the full table is resident.
- Upload resident GPU opacities during setup. Compare keeping encoded integer
  tables resident and decoding the tile on device with storing decoded
  float32 or float64 values. Keep the host cache optional and size it by bytes.
  Measure live intermediates and allocation churn separately from device
  allocator reservations, and profile gradients as well as forward passes.
- Batch model inputs independently of wavelength tiling. Start with a small
  set of compiled batch and tile shapes. Measure whether wider wavelength
  tiles improve GPU utilization for small atmosphere batches before selecting
  an automatic policy. Account for padding, recompilation, and the memory
  cost of batched intermediates.
- Keep float64 as the reference precision. For float32, keep opacities in log
  or encoded form until needed, and scale dimensional quantities before
  products, divisions, or exponentiation. For example, use dimensionless
  optical depths and normalize geometry and source terms with appropriate
  reference scales. Document the scale and conversion back to physical units
  for each solver. Test spectra and gradients over representative extremes to
  catch overflow, underflow, and loss of precision. Physically negligible
  contributions, such as transmission through a very opaque layer, can round
  to zero.

## Implementation sequence

1. **CPU resident resampled transmission.** Implement the minimal API, load a
   small real or generated opacity table, and compute float64 transit depths
   with the tile kernel. Check agreement with experimental Numba and core
   PICASO, add an analytic case, and differentiate a scalar objective through
   the public spectrum call. Measure warmed single-core time and peak memory.
2. **Prove the streaming boundary.** Add a minimal CPU HDF5 tile loop that
   reuses the kernel. Match resident results across several tiles, including a
   partial last tile. Measure memory as the wavelength grid grows at fixed
   tile size. This step can use uncached reads.
3. **GPU resident transmission.** Run the same kernels on CUDA. Batch
   atmospheres, check float32 scaling and gradients against float64, and measure
   throughput over batch and wavelength tile sizes. Compare quantized and
   decoded residency, and run the matched PLATON 7 comparison.
4. **Complete the CPU modes.** Add the optional bounded streaming cache and
   verify the streamed differentiation design. Add resident correlated-k
   interpolation, gas mixing, and quadrature, and verify that mode on both
   CPU and GPU. Measure single-core performance on resampled and correlated-k
   cases. Evaluate optional CPU wavelength parallelism once those baselines
   are stable.
5. **Port thermal emission and reflected light.** Reuse the API and tile
   design. Cover the existing 1D boundary conditions, scattering, cloud
   handling, and geometry in parity tests. Establish solver-specific precision
   and gradient tolerances before considering the 1D rewrite complete.

## Tests and benchmarks

Keep JAX tests under `tests/experimental_jax/`.

- `test_numba_parity.py` compares with `picaso.experimental` during the port
  using the same inputs and opacity tables. `test_core_parity.py` compares with
  core PICASO and records any grid, geometry, or output convention needed to
  align the runs.
- Solver tests cover analytic limits, finite-difference checks of gradients
  away from nonsmooth points, batch versus individual calls, resident versus
  streamed calls, and tiling. Keep tiny fixtures reproducible from a clean
  checkout.
- Start with local tests. Add a small Linux CPU GitHub Actions job for this
  directory with the first working transit implementation. Start GPU checks on
  demand on real hardware. Verify device placement, both precisions, batching,
  and a gradient through a device-resident scalar likelihood. Keep throughput
  and memory benchmarks separate from pass/fail CI.
- For CPU comparisons, match the spectral and vertical grids, gases, opacity
  representation, and thread count. Report HDF5 setup, cold compilation,
  warmed end-to-end execution, peak RSS, and allocation behavior. For
  streaming, report cache and tile sizes and distinguish cold from warm reads.
- For PLATON 7, pin the version and match GPU, precision, wavelength range and
  actual wavelength count, vertical layers, gas set, and enabled physics as
  closely as the two implementations allow. Report any residual differences.
  Synchronize GPU timings, report setup and compilation separately, and
  compare both single-atmosphere latency and throughput over a shared sweep
  of batch sizes. Include peak VRAM and compare numerical accuracy on the
  matched workload alongside timing.

## Running the first transit implementation

Install the optional dependency with `python -m pip install -e '.[jax]'` and set
`JAX_ENABLE_X64=1` before starting Python.

```python
from picaso.experimental_jax import Radtran

rt = Radtran("opacities.h5", ["N2", "CO2"], [28.0, 44.0], tile_size=512)
wavelength_um, transit_depth = rt.spectrum(
    [0.01, 0.1, 1.0],
    [230.0, 250.0, 275.0],
    [[0.98, 0.98, 0.98], [0.02, 0.02, 0.02]],
    planet_radius_cm=6.3781e8,
    planet_mass_g=5.9722e27,
    star_radius_cm=6.957e10,
    reference_pressure_bar=1.0,
)
```

This first implementation covers clear-sky transit with resampled molecular
opacity, continua, and Rayleigh scattering. Resident opacity tables are
decoded to float64 log values at setup. The initial Rayleigh setup reuses the
existing host implementation. For single-core benchmarks, pin the process to
one logical core before importing JAX. Run the focused tests with
`python -m pytest tests/experimental_jax`.

Use `Radtran(..., opacity_mode="streamed")` to read the same HDF5 data one
wavelength tile at a time. The file must remain available for each spectrum
call. The streamed driver identifies the molecular pressure–temperature and
continuum temperature rows needed for interpolation once per atmosphere.
It reads these rows into a reusable tile buffer, including for the last
partial tile. The buffer uses bucketed row counts so nearby atmospheres can
reuse compiled kernels. It computes Rayleigh cross
sections per tile. This initial streamed mode runs eagerly, and caching and
end-to-end streamed differentiation are later milestones. Use resident mode
for transformations of `Radtran.spectrum` such as `jax.jit` and `jax.grad`.
