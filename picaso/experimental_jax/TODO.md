# Before the upstream JAX PR

- [ ] **Scientific citations.** Match the implemented methods to PICASO's [citation policy](../../docs/contribution.rst). Register the relevant `@cite` functions and DOIs, record methods used by `case.spectrum()` for `display_references`, and test with and without JAX. Keep standalone spectra independent of the reference directory.
- [ ] **Upstream documentation.** Agree with Natasha on installation guidance and whether to include a short Jupytext tutorial. If included, lead with GPU batching and timed spectra, then show a derivative. Keep a CPU path and decide how the docs build will handle optional JAX.

Until agreed otherwise, keep changes within `picaso/experimental_jax/`, `tests/experimental_jax/`, `.github/workflows/experimental-jax.yml` and the minimal `picaso()` dispatch in `picaso/justdoit.py`. Agree on additional paths before editing the shared citation registry, tests or docs.
