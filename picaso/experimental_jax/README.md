# Experimental JAX radiative transfer

This folder implements a subset of PICASO using JAX. JAX has several benefits, including its ability to leverage GPUs and do automatic differentiation. This JAX implementation can compute 1D transmission, thermal emission and reflected light spectra, adopting the HDF5 file format for resampled opacities.

## API options

**Standalone API** — The code in this folder can be used on its own. To set up, first create a Conda environment that has Python (>=3.11), Pip, NumPy, JAX (>=0.4.26) and h5py. Next, from the root directory of this repository, run `python -m pip install --no-deps .`, with the relevant Conda environment active. That is it! The environment should be able to run the example below, so long as you have an HDF5 opacity file that contains CO2 opacity. Crucially, using this JAX folder does not depend on the `reference` folder that is required in a full PICASO installation, and also does not depend on the other PICASO dependencies (e.g., numba, astropy, etc.).

```python
from picaso.experimental_jax import Atmosphere, Planet, Radtran, Star

model = Radtran(
    opacity_filename="opacities.h5", 
    species=["N2", "CO2"]
)

atm = Atmosphere(
    pressures=[0.01, 0.1, 1.0], # bar
    temperatures=[250, 270, 290], # K
    mixing_ratios=[[0.99, 0.99, 0.99], [0.01, 0.01, 0.01]] # Volume mixing ratios
)
planet = Planet(radius=1.0, mass=1.0) # Earth units
star = Star(radius=1.0) # Solar radii

transit = model.transmission_spectrum(
    atmosphere=atm, 
    planet=planet, 
    star=star
)
wavelength_um, depth = transit.wavelength, transit.transit_depth
```

**PICASO API** — This JAX implementation can also be used through the standard PICASO API. Follow the standard instructions for installing the full PICASO package and install JAX in the same environment, then the workflow looks like the following

```python
import astropy.units as u
import pandas as pd
from picaso import justdoit as jdi
from picaso.experimental_jax import interface

opacity = interface.opannection(filename_db="opacities.h5")

case = jdi.inputs()
case.gravity(radius=1.0, radius_unit=u.R_earth, mass=1.0, mass_unit=u.M_earth)
atm = pd.DataFrame({
    "pressure": [0.01, 0.1, 1.0], # bar
    "temperature": [250, 270, 290], # K
    "N2": [0.99, 0.99, 0.99],
    "CO2": [0.01, 0.01, 0.01]
})
case.atmosphere(df=atm)
case.star(
    opacity,
    filename="star.txt",
    w_unit="um",
    f_unit="erg / (s cm3)",
    radius=1.0,
    radius_unit=u.R_sun
)

transit = case.spectrum(
    opacity,
    calculation="transmission"
)
wavenumber, depth = transit["wavenumber"], transit["transit_depth"]
```

**Different defaults between the APIs** - Depending on which API you use above, there are slight different defaults which are detailed below. There are also physics differences between the JAX code and the core PICASO implementation, but that is detailed in a later section.

| Choice | Standalone | PICASO interface |
| --- | --- | --- |
| Output grid | Increasing wavelength (µm), inclusive `wavelength_range` | Increasing wavenumber (cm⁻¹), exclusive `wave_range` in µm |
| Cloud interpolation | Linear in wavelength | Linear in wavenumber |
| Reflected Raman | Off by default. Explicit Pollack stays on as abundances vary. | Uses the bundle setting. PICASO can disable Pollack if H₂ is absent or below 70% at any level. Set `approx` after `atmosphere` for a fixed choice. |

## Precision

JAX defaults to float32. For float64, set `JAX_ENABLE_X64=1` before starting Python. Care has been taken to reduce the risk of overflow and underflow in float32 calculations.

## Performance and memory

The code can be run on either CPUs or GPUs, and has three different treatments for how opacities are dealt with

```python
model = Radtran(
    opacity_filename="opacities.h5", 
    species=["N2", "CO2"],
    device="gpu", # "cpu" is the default.
    opacity_mode="resident" # Default is "resident" if "gpu" and "streamed" if "cpu". "streamed_cached" is an option too.
)
```

- `opacity_mode="resident"` means that the selected opacity tables for the requested wavelength range are loaded into RAM. If `device="gpu"`, then the opacities are loaded into VRAM. This mode permits the fastest execution. GPU execution requires `opacity_mode="resident"`.
- `opacity_mode="streamed"` or `opacity_mode="streamed_cached"` does not load the opacity file into RAM. During a spectral call, opacities are loaded on-the-fly from the opacity file. This permits really low peak memory usage, which is needed for high resolution spectral files and systems that do not have that much memory. `"streamed_cached"` using caching to speed up opacity reads, at the expense of using a bit more peak RAM.

All radiative transfer is done in "chunks" or "tiles" as a function of wavelengths, controlled by the `tile_size` argument of each spectral routine. If `tile_size = 4096` (default for resident CPU mode), then the code will load opacities for only 4096 wavelength points at a time, perform radiative transfer, then move on to the next chunk of wavelengths. Streamed modes default to the HDF5 wavelength chunk width when the selected tables share one, and 4096 otherwise. This approach is crucial for both keeping peak memory low with both CPU and GPU execution.

The GPU can leverage up to 2 levels of parallelization for transmission and thermal, and 3 levels for reflected light. To do parallel calculations over different atmospheric inputs, you must use `jax.vmap`:

```text
                             ┌─────┐
                             │ GPU │
                             └──┬──┘
                ┌───────────────┴───────────────┐
      Atmosphere + clouds A           Atmosphere + clouds B          Inputs (jax.vmap)
        ┌───────┴───────┐               ┌───────┴───────┐
       λ₁              λ₂              λ₁              λ₂            Wavelengths within a tile
    ┌───┴───┐       ┌───┴───┐       ┌───┴───┐       ┌───┴───┐
  Ray 1   Ray 2   Ray 1   Ray 2   Ray 1   Ray 2   Ray 1   Ray 2      Angle pairs (reflected light only)
```

Suppose you batch `B` atmospheric inputs with `jax.vmap` with a `tile_size` of `T` and `A` angle pairs (`angle_group=A`). The most optimal values of `B`, `T`, and `A` will depend on the problem and on the GPU in use. By default `T` is set to 16,384 and `A` is set to 1 (i.e. not parallel). So, you should fiddle with these parallel dimensions to see what works best for you.

## Physics differences

There are several physical and numerical differences between this JAX implementation and core PICASO, all of which are detailed in the table below.

| Quantity | JAX treatment and reason |
| --- | --- |
| Rayleigh scattering | PICASO extrapolates oscillator fits into the UV. To avoid poles, JAX freezes each fit below its cutoff and retains λ⁻⁴ scaling. Cutoffs in µm are 0.095 for H₂, 0.10 for CO₂, 0.11 for O₂ and 0.16 for NH₃. |
| Composition | JAX normalizes mixing ratios at each level and assigns `e-` the electron mass explicitly. PICASO can use profiles as supplied and parse `e-` as a molecular formula. |
| Hydrostatic radii | JAX integrates reciprocal radius to account for changing gravity within a step. This is exact for constant temperature and molecular mass. PICASO steps with the starting gravity. |
| Transit area | JAX uses the exact projected shell area proportional to `r_outer² − r_inner²`. PICASO's `2 r dz` can use the adjacent shell's width. The tangent remains at the inner edge with density evaluated at the outer level. |
| Thermal scattering | JAX weights cloud asymmetry by the cloud fraction of total scattering because Rayleigh scattering has zero first moment. Using cloud asymmetry directly can affect the clear-sky limit. |
| Reflected light | For delta-Eddington scaling, JAX uses `g_mix = f_cloud × g_cloud` with the cloud fraction of scattering. The forward fraction is `g_mix²` in place of `g_cloud²`, and the corrected diffuse moment is `g_mix / (1 + g_mix)`. Direct single scattering retains `g_cloud`. See [Batalha et al. (2019), Eq. 12](https://arxiv.org/pdf/1904.09355#page=5) and [#454](https://github.com/natashabatalha/picaso/issues/454). |

