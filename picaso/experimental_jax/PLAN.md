# Experimental JAX radiative transfer

## Goal and scope

Build a standalone, differentiable 1D radiative-transfer solver in
`picaso/experimental_jax/`. Start with transmission and use it to settle the
API, opacity access, batching, differentiation, and memory design before
porting thermal emission and reflected light.

Use the experimental Numba solver as a reference for atmosphere preparation,
numerical solvers, and memory behavior. The JAX implementation is intended
to replace that experimental path once it reaches parity and meets the
performance goals.
The long-term plan is to remove `picaso/experimental/` after the transition.
During development both implementations can be run side by side.
The first phase covers 1D spectra, including reflected light, Raman scattering,
and correlated-k. Longer term, extend the same numerical kernels to
three-dimensional atmospheres and to a batchable JAX rewrite of PICASO's
climate models. Integration with the main PICASO interface is outside the
first phase. Core PICASO is the long-term numerical reference. Keep JAX
an optional dependency for existing PICASO users and keep standalone
spectra independent of the main PICASO reference-data directory.

| Target | First-phase behavior | Success criterion |
| --- | --- | --- |
| CPU | Float64 by default, with optional float32. Resampled opacities can be streamed from HDF5 with an optional bounded cache or preloaded into RAM. Correlated-k opacities are resident. Single-core operation is the normal mode and benchmark baseline. | Warmed single-core performance is comparable to experimental Numba on matched cases. With streaming, peak memory and allocation churn are comparable to the Numba path, and working memory beyond inputs and the returned spectrum is bounded by tile size and cache budget on a normal laptop. |
| GPU | Resident opacities. Users can select float64 or float32. Parallel work spans wavelengths and batches of atmospheres or other model inputs. | Beat PLATON 7 on the same GPU in a matched transmission benchmark. Measure both single-spectrum latency and batched throughput, including the small batches a retrieval can request. |

Wavelength parallelism on multiple CPU cores is desirable. Evaluate it after
establishing the single-core baseline, using the same numerical kernels.

## Integration on experimental_jax_v2

1. Establish the CPU and GPU baseline with the existing JAX reader and
   fixtures. Keep the standalone Numba package available for comparisons.
   Core PICASO uses its own solver dispatch.
2. Report JAX thermal emission at the top level, following PICASO #443.
   Check the pure absorption solution and its temperature derivative,
   and compare both lower boundary conditions with core PICASO. The
   experimental Numba solver still reports the top layer midpoint.
3. Use core `OpacityFile` for HDF5 v2 validation and process metadata.
   Resident and streamed reads keep increasing wavelength order and
   decode uint16 tables using `log10_min` and `log10_max`. Use CGS
   coefficients directly. Cross sections (cm²) multiply one number
   density and binary coefficients (cm⁵) multiply two, including the
   electron density for `H-ff` and `H2-`.
4. Interpolate log opacity in inverse temperature for both molecules
   and continua, with log pressure for molecules. Compare off-grid
   spectra with core PICASO after reversing its spectral order. Use
   shared temperature knots for Numba comparisons because that solver
   interpolates in kelvin.
5. Validate transmission, thermal emission, and reflected light with
   analytic cases and core PICASO before further performance tuning.
   Keep large opacity files and machine-specific benchmarks local.

## Contribution boundaries

Keep changes within these paths:

- `picaso/experimental_jax/`
- `tests/experimental_jax/`
- `.github/workflows/experimental-jax.yml`

Get explicit agreement before changing any other path.

Include an AI co-author trailer in each commit made by an AI. For Codex, use
`Co-authored-by: Codex <codex@openai.com>`.

## Design

### Design principles

- Share atmospheric preparation, table decoding and interpolation, and
  opacity accumulation across solvers. Give each solver its own compiled
  tile kernel so it assembles only the optical quantities it uses. Specialize
  on the RT mode and structural options at trace time. Keep temperatures,
  abundances, and other physical inputs as arrays so they can vary across
  a batch and remain differentiable.
- Reuse compiled kernels as atmospheric parameter values change. For a
  fixed model configuration, input shapes, and dtypes, varying temperatures,
  abundances, and other numeric inputs must not trigger recompilation in
  resident or streamed mode. In particular, crossing opacity grid boundaries
  or changing the number of selected opacity rows must not change a compiled
  buffer shape. Use fixed shapes even when value-dependent sizing would make
  individual calls faster. Verify reuse across changing row selections.
- Keep the column calculation independent of disk integration. Pass viewing
  and illumination geometry to the solver so a future 3D calculation can
  batch distinct atmospheric columns and combine their intensities over the
  disk. Keep the wavelength tile and column batch independent.
- Keep the layer flux calculation reusable for climate. Climate needs
  upward and downward fluxes at atmospheric levels and integration over
  wavelength, likely with correlated-k quadrature. Assemble those outputs
  in a climate-specific caller so spectra and climate runs can each compute
  only the quantities they need. Keep each column solve compatible with
  JAX compilation and batching for repeated climate iterations.
- Keep spectral coupling explicit. Correlated-k adds opacity mixing and
  quadrature within a spectral bin. Raman redistributes light between
  wavelengths and can need data outside a tile. Handle those dependencies
  where the respective modes need them so existing independent-wavelength
  kernels retain their tile and memory behavior.
- Preserve established performance when adding physics or sharing code.
  Compare warmed single-spectrum latency and batched throughput before
  and after changes to shared kernels. Use the existing CPU resident,
  CPU streamed, and GPU resident baselines as applicable. Check compilation
  time and peak memory for changes that affect shapes or intermediates,
  including gradients. Quantify any regression and agree on the tradeoff
  before accepting it.
- Choose portable defaults. Treat performance optima measured on one
  machine or workload as local tuning guidance. Keep settings such as
  wavelength tile size configurable, and use evidence across hardware,
  precisions, and workloads before changing a general default.

### Spectrum interface

- Follow the experimental Numba call style with
  `radtran.transmission_spectrum(atmosphere, planet, star=star)`. Return
  wavelengths and spectra on the selected RT grid. Batched spectra have
  leading batch axes and a final wavelength axis. A caller can define its
  own binning, likelihood, and inverse problem. In resident GPU mode the
  outputs stay on device unless the caller transfers them.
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
- In streamed mode, keep HDF5 reads on the host. Use fixed-shape tile
  reads and reread tiles in reverse mode for transmission, thermal emission,
  and reflected light. Verify compilation reuse and bounded working memory.
- For opacity interpolation, use the right-hand derivative at interior
  knots in increasing temperature or pressure, the interior derivative at
  endpoints, and zero slope outside the table or on a singleton axis.
  Define the gradient convention for correlated-k sorting ties when that
  path lands.

### Opacity access, tiling, and precision

- Use discrete wavelength samples for resampled opacities. For future
  correlated-k tables, require explicit bin edges and quadrature points
  and weights. Keep file access, caching, and device placement outside
  the numerical kernel.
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
7. **Add Raman scattering to reflected light.** Verify redistribution across
   wavelength tiles against PICASO and measure the cost on matched spectra.

## Tests and benchmarks

Keep JAX tests under `tests/experimental_jax/`.

- Use core PICASO as the primary reference for lasting solver parity tests.
  Compare at matched optical inputs when testing a solver kernel, and record
  any grid, geometry, or output conventions needed to align the runs.
  Comparisons with `picaso.experimental` help validate the port using the
  same synthetic opacities in each solver's own format. Migrate those
  checks to core PICASO or analytic fixtures before removing the
  experimental Numba implementation.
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
