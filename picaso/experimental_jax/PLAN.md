# Experimental JAX radiative transfer

## Goal and scope

The first PR delivers standalone, differentiable 1D transmission, thermal
emission and reflected light using resampled PICASO HDF5 v2 opacities.
Include clouds and patchy clouds, the Pollack Raman approximation, batching,
automatic differentiation, CPU resident and streamed execution, and GPU
resident execution. Keep JAX optional and standalone spectra independent
of the main PICASO reference-data directory.

Also support single-atmosphere forward calculations through PICASO's
existing `inputs.spectrum()` workflow with an opt-in JAX opacity connection.
Both interfaces use the same JAX solvers.

Preserve core PICASO's physical assumptions and discretizations where practical.
Allow demonstrated bug fixes and justified numerical reformulations for JAX.
Discuss new physical models or changes to quadrature separately. Record each
intentional difference, its rationale and its validation in [PHYSICS.md](PHYSICS.md)
and review that list when preparing the PR.

Defer correlated-k, full Raman redistribution and a custom bounded streaming
cache. CPU streaming can already reuse HDF5's built-in chunk caches through
`streamed_cached`. Longer-term goals include 3D atmospheres and climate
calculations.

| Target | First PR behavior | Success criterion |
| --- | --- | --- |
| CPU | Float64 by default, with optional float32. Stream resampled opacities from HDF5 or preload them into RAM. Single-core operation is the normal mode and benchmark baseline. | Warmed single-core throughput, peak streaming memory and allocation churn should be comparable to the recorded experimental Numba baseline on matched cases. Keep streaming working memory beyond inputs and the returned spectrum bounded by tile size and HDF5 buffers on a normal laptop. |
| GPU | Resident opacities. Users can select float64 or float32. Parallel work spans wavelengths and batches of atmospheres or other model inputs. | Beat PLATON 7 on the same GPU in a matched transmission benchmark. Measure both single-spectrum latency and batched throughput, including the small batches a retrieval can request. |

Wavelength parallelism on multiple CPU cores is desirable. Evaluate it after
establishing the single-core baseline, using the same numerical kernels.

## Scientific alignment with core PICASO

The standalone experimental Numba package has been retired. Core PICASO
continues to use its production Numba kernels. JAX validation uses analytic
solutions, independent numerical checks and core PICASO directly.

1. Report JAX thermal emission at the top level, following PICASO #443.
   Check the pure absorption solution and its temperature derivative,
   and compare both lower boundary conditions with core PICASO.
2. Use core `OpacityFile` for HDF5 v2 validation and process metadata.
   Resident and streamed reads keep increasing wavelength order and
   decode uint16 tables using `log10_min` and `log10_max`. Use CGS
   coefficients directly. Multiply cross sections (cm²) by the absorber
   column. For binary coefficients (cm⁵), also include the pressure-averaged
   partner density for CIA or the layer electron density for `H-ff` and `H2-`.
3. Interpolate log opacity in inverse temperature for both molecules
   and continua, with log pressure for molecules. Compare off-grid
   spectra with core PICASO after reversing its spectral order.

### Native JAX defaults

Use the effective defaults of the corresponding 1D PICASO workflows as
the starting point for native `Radtran` calls. Follow them unless there
is a specific scientific, numerical or usability reason to differ.
Review these choices independently of the adapter.

- Check the reference configuration, method defaults and changes made by
  atmosphere and stellar setup. Compare reference pressure, opacity
  interpolation, surface and cloud assumptions, phase quadrature, Toon
  coefficients, phase functions, delta-Eddington scaling and Raman treatment.
- **Raman scattering.** Keep `raman="none"` as the native default and
  make `"pollack"` an explicit choice. Keep that choice fixed as abundances
  vary. PICASO's 70% H₂ threshold would introduce a discontinuous switch
  in the forward model during differentiation and retrievals.
- **Opacity interpolation.** Keep linear interpolation of log opacity
  in inverse temperature and, for molecular tables, log pressure.
  Nearest-neighbor lookup gives zero opacity derivatives within each
  grid cell and jumps at selection boundaries.
- Keep native defaults self-contained. Verify them with small tests that
  omit the relevant arguments and compare against explicit reference
  settings. Document intentional scientific differences in [PHYSICS.md](PHYSICS.md),
  including those needed for differentiation. Keep JAX execution choices
  such as device, opacity residency and tiling separate from this audit.

## Optional PICASO interface

Keep the native API in `picaso.experimental_jax`. Put the connection,
validation and conversions in `picaso/experimental_jax/interface.py`.
Users opt in explicitly, for example with an existing PICASO input bundle.

```python
from picaso.experimental_jax import interface

opacity = interface.opannection(filename_db="opacities.h5", device="cpu")
result = case.spectrum(opacity, calculation="transmission")
```

### Imports and dispatch

- Do not import or re-export `interface` or `opannection` from
  `experimental_jax/__init__.py`. A standalone `Radtran` calculation must
  keep working with the current lightweight dependencies, without
  `justdoit`, its additional packages or PICASO reference data.
- Keep the existing `justdoit.opannection` and ordinary PICASO execution
  independent of JAX. Importing even a submodule of `experimental_jax`
  initializes its parent package, so avoid such imports in `justdoit.py`.
- Add a small early dispatch in `justdoit.picaso` before it reads
  solver-specific opacity attributes. Prefer a private method on the
  connection that accepts the bundle and requested options. Connections
  without that method follow the existing path. Keep all JAX-specific
  logic in the adapter.

### Supported workflow

- Start with resampled HDF5 v2, one 1D atmosphere per call and ordinary
  spectrum dictionaries. Implement transmission first, then Toon thermal
  emission and reflected light. Support the native CPU and GPU opacity
  modes and precision choices. Use the native API for batching, external
  `jax.jit`, gradients and device-resident results.
- Expose the selected spectral grid (`wno`, `nwno`) at connection setup.
  Check what `inputs.star()` and `inputs.spectrum()` need before they
  reach dispatch. Construct `Radtran` once the profile supplies the species.
  Reuse it across compatible calls, including changes to temperatures and
  abundances. Handle species changes explicitly, keep mixing ratios aligned
  with the model's species order and release cached datasets on close.
- Translate the pressure grid, radius at the reference pressure, mass, stellar inputs,
  clouds, surface, phase geometry, opacity exclusions and supported RT
  settings. Preserve the requested treatment, including patchy clouds and
  Pollack Raman where applicable. Keep conversions outside numerical kernels.
- Return NumPy arrays in PICASO's increasing wavenumber order with matching
  units and keys such as `wavenumber`, `transit_depth`, `thermal` and
  `albedo`. Include planet-to-star ratios where inputs allow. Document
  the supported keys for each calculation.
- Reject unsupported requests with a clear error naming the option and
  supported alternatives. Examples include 3D, climate, correlated-k,
  spherical harmonics, full Raman redistribution, level fluxes, opacity
  plots and full atmospheric diagnostics. Never silently change the
  physics or fall back to another solver.

## Contribution boundaries

Keep changes within these paths:

- `picaso/experimental_jax/`
- `picaso/justdoit.py` for the minimal connection dispatch in `picaso()` only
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

### Native JAX spectrum interface

- Use explicit solver methods such as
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
  float32 or float64 values. Account for HDF5 buffers in host memory estimates.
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

## Remaining stages for the first PR

1. **Defaults and compatibility audit.** First compare native JAX defaults
   with the corresponding PICASO workflows and review any discrepancies.
   Then map adapter inputs, supported options and output conventions,
   including how to handle unsupported defaults.
2. **Transmission.** Implement the connection, dispatch and 1D transmission.
   Verify import isolation, input conversion, output ordering and model reuse.
3. **Thermal and reflected light.** Add supported settings and outputs.
   Validate stellar inputs, surfaces, clouds, phase geometry and errors.
4. **Usability and documentation.** Review both APIs, optional dependencies
   and installation. Provide equivalent spectrum examples, a native
   differentiable retrieval example, tuning guidance and scientific
   limitations. Prepare upstream CI.
5. **PR preparation.** Reconcile HDF5 review changes and synchronize with
   upstream dev. Review the complete diff, decide whether to curate submission
   history, and prepare a validation report and PR description.

## Tests and benchmarks

Keep standard JAX tests under `tests/experimental_jax/`. They run without
external opacity files using analytic cases and small generated fixtures.
Run the CPU suite in GitHub Actions and GPU checks on demand.

Test import isolation in fresh Python processes. Run a native spectrum
without the adapter's extra dependencies or reference data. Verify that
ordinary PICASO works without JAX in its own environment. Keep tests that
require the full PICASO installation separate from lightweight native tests.
Compare `case.spectrum()` with direct `Radtran` calls on matched inputs,
including units, spectral order and dictionary keys. Check unsupported
options and verify repeated calls reuse compiled kernels and resident tables.

Develop extended validation locally with a user-supplied HDF5 file. Record
required species, wavelength and pressure-temperature coverage for each case.
Discuss inclusion with upstream before adding these checks to the repository.
Keep large data and machine-specific benchmarks local.

- Use core PICASO as the primary reference for lasting solver parity tests.
  Compare at matched optical inputs when testing a solver kernel, and record
  any grid, geometry, or output conventions needed to align the runs.
  Check vertical convergence, thermal boundary conditions, reflected energy
  and phase curves. Quantify float32 errors against float64 in physical units.
- Solver tests cover analytic limits, finite-difference checks of gradients
  away from nonsmooth points, batch versus individual calls, resident versus
  streamed calls, and tiling. Keep tiny fixtures reproducible from a clean
  checkout.
- Verify GPU device placement, both precisions, batching,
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
