# Scientific differences from core PICASO

Use this list when reviewing the resampled 1D JAX solvers and preparing the
PR. The reference is core PICASO on this branch (upstream `dev` at
`6baad55` plus the HDF5 v2 changes), using Toon for thermal and reflected
light. Recheck these differences when updating the core base.

## Intentional differences

| Quantity | JAX behavior and rationale | How to compare |
| --- | --- | --- |
| Rayleigh scattering | Core extrapolates four oscillator fits into the ultraviolet. JAX holds each fit fixed below its cutoff and retains the wavelength⁻⁴ scattering factor to avoid extrapolating across poles. | `test_rayleigh.py` evaluates the core fits down to 0.095 µm for H₂, 0.10 µm for CO₂, 0.11 µm for O₂ and 0.16 µm for NH₃, then checks the short-wavelength scaling. |
| Composition | JAX normalizes the supplied mixing ratios at each level. Core can use a user profile as supplied. JAX assigns `e-` the electron mass explicitly, avoiding the core molecular formula parsing problem. | Supply complete normalized profiles and match the molecular weights, including the electron convention. See `test_opacity_hdf5.py` for hydrogen processes. |
| Hydrostatic radii | Core takes a scale-height step using the starting gravity. JAX integrates reciprocal radius with the same endpoint temperature and molecular mass. This accounts for varying gravity within the step and is exact for constant temperature and molecular mass. | Compare to the isothermal solution and refine the grid. Hold radii fixed to isolate transfer. See `test_float32.py` and `test_transit_convergence.py`. |
| Transit area | JAX weights each shell by the exact projected area proportional to `r_outer² − r_inner²`. Core uses `2 r dz` with a width that can refer to the wrong shell. This affects even the fully opaque limit. | `test_core_parity.py` supplies equivalent widths to core. The tangent still lies at the inner edge and the chord density still uses the outer level's pressure and temperature. A different chord quadrature is outside this PR. |
| Thermal cloud scattering | Core Toon receives the cloud asymmetry directly. JAX uses `g_cloud × S_cloud / (S_cloud + S_ray)`, where S denotes scattering optical depth. Rayleigh has zero first moment. A vanishing cloud must leave the clear flux independent of its asymmetry. | `test_core_parity.py` feeds the mixture moment to core Toon. `test_thermal.py` checks zero and nearly zero cloud depth. |
| Reflected delta-Eddington correction | Core removes a forward fraction `g_cloud²` from the mixture. Following [Batalha et al. (2019), Eq. 12](https://arxiv.org/pdf/1904.09355#page=5), JAX uses `g_mix = f_cloud × g_cloud` where `f_cloud` is the cloud share of scattering. The forward fraction is `g_mix²` and the corrected diffuse moment is `g_mix / (1 + g_mix)`. Direct single scattering retains `g_cloud`. See [#454](https://github.com/natashabatalha/picaso/issues/454). | `test_reflected.py` checks the thin-cloud limit and compares Toon at matched optical properties. |

## Defaults and the PICASO interface

Both entry points use the same JAX physics described above. The optional
[`interface.opannection`](interface.py) accepts a PICASO input bundle through
`case.spectrum()`. Match these choices when comparing spectra.

| Choice | Native JAX | PICASO interface |
| --- | --- | --- |
| Opacity lookup | Linear interpolation of log opacity in inverse temperature and, for molecules, log pressure. Nearest lookup would give zero opacity derivatives inside each cell. | Same. Set `query_method="linear"` on an ordinary PICASO connection for comparison. |
| Reflected Raman | Off by default. Explicit Pollack stays on as composition varies, avoiding a discontinuous switch during differentiation. | Uses the bundle's setting. PICASO starts with Pollack and can turn it off when H₂ is absent or falls below 70% at any level. For a fixed choice, call `approx(raman=...)` after `atmosphere()` with all desired approximations. |
| Cloud interpolation | Linear in wavelength. | Linear in wavenumber as in PICASO. To compare, interpolate the cloud properties onto the opacity grid in wavenumber before using the native API. |
| Spectral grid | Increasing wavelength in µm, including exact range endpoints. | Increasing wavenumber in cm⁻¹, excluding exact `wave_range` endpoints. |

## Shared conventions worth preserving

- Use gravity at both bounding radii for the layer average. Report thermal
  flux at the top level. Both agree with the core reference above.
- For layer pressure difference ΔP, mean gravity g and mean particle mass m,
  the number column is N = ΔP / (g m). Cross sections multiply the absorber
  column xᵢ N. For ordinary collision-induced absorption (CIA), multiply by
  the additional partner factor xⱼ ⟨n⟩. Assuming linear 1/T in pressure as
  in `compute_opacity`, the pressure average of P/(kT) is

  ```
  ⟨n⟩ = [(2 P_top + P_bottom) / T_top + (P_top + 2 P_bottom) / T_bottom] / (6 k)
  ```

  This is core's `COEF1` integral in CGS, factored to avoid subtracting
  nearly equal powers of pressure. For `H-ff` and `H2-`, use the electron
  density at geometric mean pressure and arithmetic mean temperature.
  `H-bf` uses the H⁻ column alone. See `test_core_parity.py` for independent
  integration and `test_opacity_hdf5.py` for unit conversion.

Matched-input tests isolate individual calculations. They do not establish
identical end-to-end spectra for the same user profile. Check grid convergence
and analytic limits separately before attributing residuals to a solver.

## Numerical limits and validation

- **Transmission.** Refining the pressure grid changes both the hydrostatic
  solution and the chord integration. Check convergence in transit-depth ppm
  at the wavelengths of interest. Agreement between precisions alone cannot
  establish adequate vertical resolution.
- **Thermal emission.** A temperature jump across an optically thin layer
  makes the Planck slope per unit optical depth large. JAX shifts the Toon
  homogeneous modes when matching layer boundaries, then restores them for
  the angular integral. This preserves the transfer equations while avoiding
  cancellation in the interface solve. The transparent-layer limit in
  `test_thermal.py` checks flux and its optical depth derivative.
- **Reflected energy.** For a Lambert surface behind pure absorption,
  `test_reflected.py` checks the phase integral against the product of
  incident and outgoing hemispheric transmission. With multiple scattering,
  core and JAX Toon can both depart from exact energy conservation. For
  example, six equal layers with total vertical optical depth one above a
  white Lambert surface returned about 0.952 of the incident power for
  Rayleigh scattering and 0.972 for isotropic clouds. These used scattering
  albedos 0.99999 and 1 − 10⁻⁸ respectively, the default two-stream settings,
  32 × 32 disk nodes and 32 Gauss–Legendre nodes in cosine of phase.
  Doubling the disk order from 16 to 32 changed either fraction by less
  than 0.0001. Use these values only to diagnose the shared limitation.
