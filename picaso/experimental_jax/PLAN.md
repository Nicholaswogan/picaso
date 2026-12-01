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

## Contribution boundaries

Keep changes within `picaso/experimental_jax/`, `tests/experimental_jax/`,
and the GitHub Actions configuration under `.github/workflows/`. This keeps
merges and rebases against upstream straightforward. Get explicit agreement
before touching other paths, including core PICASO, the existing Numba
experimental solver, and repository-wide packaging or configuration.

Include an AI co-author trailer in each commit made by an AI. For Codex, use
`Co-authored-by: Codex <codex@openai.com>`.

## Design

### Spectrum interface

- Follow the experimental Numba call style with
  `radtran.spectrum(atmosphere, planet, star=star)`. Return wavelengths and
  spectra on the selected RT grid. Batched spectra have leading batch axes
  and a final wavelength axis. A caller can define its own binning,
  likelihood, and inverse problem. In resident GPU mode the outputs stay
  on device unless the caller transfers them.
- Set the species names, their order, and their molecular weights when
  initializing `Radtran`. This fixes the species layout and determines
  which opacity tables to load or stream. Include background gases in the
  species list. `Atmosphere` holds level pressures,
  level temperatures, mixing ratios, and reference pressure. The
  mixing-ratio array uses `(species, level)` order, with rows aligned to
  `Radtran`'s species order and checked against its species count.
- For clear-sky transit, add `Atmosphere`, `Planet`, and `Star` as JAX pytrees
  with numeric leaves. `Planet` supplies mass and radius and `Star` supplies
  stellar radius. Unpack the objects into the existing array kernels so
  resident differentiation and batching keep working.
- Add `Clouds` for cloudy transit and reuse it for thermal and reflected
  light. Align cloud pressures with the atmospheric layers. Add `Surface`
  for thermal and reflected light, including scalar or spectral reflectance
  and the hard-surface flag. Add an optional stellar spectrum for thermal
  planet-to-star flux ratios. Add orbital distance and phase geometry when
  reflected light needs them.
- Let clouds, spectral surface reflectance, and the stellar spectrum each
  use their own wavelength grid. Pass those grids and property values to
  the device and interpolate onto the current RT tile. This keeps transfers
  and temporary memory small when the input grids are coarser than the RT
  grid. Keep interpolation differentiable with respect to the property
  values in resident mode.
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
   tile size. For uncached reads, determine the required interpolation rows
   once per atmosphere and read only those rows per tile.
3. **Object API for clear-sky transit.** Add `Atmosphere`, `Planet`, and
   `Star`. Verify that the object-based call gives matching spectra in
   resident and streamed modes and preserves resident gradients and batching.
4. **GPU resident transmission.** When GPU hardware is available, run the
   same kernels on CUDA. Batch atmospheres, check float32 scaling and gradients
   against float64, and measure throughput over batch and wavelength tile sizes.
   Compare quantized and decoded residency, and run the matched PLATON 7 comparison.
5. **Complete the CPU modes.** Add the optional bounded streaming cache and
   verify the streamed differentiation design. Add resident correlated-k
   interpolation, gas mixing, and quadrature, and verify that mode on both
   CPU and GPU. Measure single-core performance on resampled and correlated-k
   cases. Evaluate optional CPU wavelength parallelism once those baselines
   are stable.
6. **Add cloudy transit and port thermal emission and reflected light.**
   Add the remaining input objects and properties as each solver needs them.
   Reuse the API and tile design. Cover the existing 1D boundary conditions,
   scattering, cloud handling, and geometry in parity tests. Establish
   solver-specific precision and gradient tolerances before considering the
   1D rewrite complete.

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

## Running the clear-sky transit implementation

Install the optional dependency with `python -m pip install -e '.[jax]'` and set
`JAX_ENABLE_X64=1` before starting Python.

```python
from picaso.experimental_jax import Atmosphere, Planet, Radtran, Star

rt = Radtran("opacities.h5", ["N2", "CO2"])
atmosphere = Atmosphere(
    pressures=[0.01, 0.1, 1.0],
    temperatures=[230.0, 250.0, 275.0],
    mixing_ratios=[[0.98, 0.98, 0.98], [0.02, 0.02, 0.02]],
    reference_pressure=1.0,
)
planet = Planet(radius=1.0, mass=1.0)
star = Star(radius=1.0)
wavelength_um, transit_depth = rt.spectrum(atmosphere, planet, star=star)
```

Atmospheric pressures are in bar and temperatures in kelvin. Planetary
radius and mass are in Earth units, and stellar radius is in solar units.
The mixing-ratio rows follow `rt.species`. Supply arrays for the fields you
want to batch or differentiate with JAX.
By default, PICASO looks up molecular weights from the species names using
the most abundant isotope for each unlabeled element. Supply
`molecular_weights` in species order to override the lookup.

This first implementation covers clear-sky transit with resampled molecular
opacity, continua, and Rayleigh scattering. Both resident tables and streamed
tiles preserve `uint16` opacity codes from quantized HDF5 files. The JAX kernel
interpolates the codes with float64 weights, then applies the scale and offset.
The JAX Rayleigh module generates cross sections once for resident opacities.
For single-core benchmarks, pin the process to one logical core before
importing JAX. Run the focused tests with
`python -m pytest tests/experimental_jax`.

Use `Radtran(..., opacity_mode="streamed")` to read the same HDF5 data one
wavelength tile at a time. The file must remain available for each spectrum
call. The streamed driver identifies the molecular pressure–temperature and
continuum temperature rows needed for interpolation once per atmosphere.
It reads these rows into a reusable tile buffer, including for the last
partial tile. The buffer uses bucketed row counts so nearby atmospheres can
reuse compiled kernels. The driver computes Rayleigh cross sections in JAX
for each tile. This initial streamed mode runs eagerly, and caching and
end-to-end streamed differentiation are later milestones. Use resident mode
for transformations of `Radtran.spectrum` such as `jax.jit` and `jax.grad`.

`tile_size="recommended"` is the default. Inspect the resolved width with
`rt.tile_size`. Resident CPU uses 4,096 wavelengths. Streamed CPU uses the
shared HDF5 wavelength chunk width when every selected molecular and
continuum dataset has the same width, and 4,096 otherwise. The tile width is
clipped to the number of selected wavelengths. Pass a positive integer to
override the recommendation.

Use `Radtran(..., precision="float32")` to test single-precision resident transit
on CPU or GPU. Float64 remains the default and the accuracy reference. The
float32 kernel combines cross sections with bulk columns or densities in log
space before exponentiation. It also keeps the layer thicknesses from
hydrostatic integration directly and uses them to form chord lengths, so small
thicknesses survive rounding of planetary radii.

Hydrostatic preparation integrates reciprocal radius with a cumulative sum
over log-pressure intervals. With spherical gravity, each increment depends
on temperature and molecular mass at the endpoint nearer the reference level.
This integrates each interval exactly for those fixed values and lets JAX
compute the increments in parallel. Profiles that reach zero reciprocal
radius have no finite hydrostatic solution and return NaN depths.

### Resident GPU transit

Set `device="gpu"` when constructing `Radtran` to select the first JAX GPU.
Resident opacity tables are transferred during setup. The wavelength and
depth arrays returned by `spectrum` stay on `rt.device`. Streamed opacities
use the CPU.

With `tile_size="recommended"`, resident GPU uses all selected wavelengths
in a single tile. Pass a smaller integer tile size if the calculation needs
less GPU memory, for example for a large batch or a gradient.

Use `jax.vmap` to map over the atmospheric fields that vary across a batch.
Each spectrum processes wavelengths in parallel within a tile. For example,
if only the temperature profiles vary and `temperatures` has shape
`(batch, level)`:

```python
import jax

rt = Radtran("opacities.h5", ["N2", "CO2"], device="gpu")

def depth_at_temperature(temperature):
    profile = atmosphere._replace(temperatures=temperature)
    return rt.spectrum(profile, planet, star=star)[1]

depths = jax.jit(jax.vmap(depth_at_temperature))(temperatures)
```

On the Tesla V100, the `picaso-jax` Conda environment can use JAX 0.12.0.1
with CUDA 12.9. To select the CUDA 12 build for that workstation, run:

```bash
conda install -n picaso-jax --override-channels -c conda-forge \
  'cuda-version=12' 'jaxlib=*=*cuda12*'
```

Run the GPU parity tests with both JAX platforms enabled:

```bash
JAX_ENABLE_X64=1 JAX_PLATFORMS=cuda,cpu python -m pytest -q tests/experimental_jax/test_gpu.py
```
