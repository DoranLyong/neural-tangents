# JAX 0.5+ Compatibility Patches

This branch (`compat/jax-0.9`) adapts `neural-tangents` 0.6.6-dev to JAX
versions where several internal APIs were relocated or removed. Verified
against **JAX 0.9.2 + jaxlib 0.9.2** on RTX 5090 (sm_120, CUDA 12.8).

## What broke upstream

| JAX change | Removed/moved API | NT site of use |
|---|---|---|
| 0.5+ | `jax.core.{Jaxpr,JaxprEqn,Var,Literal,Primitive}` → `jax.extend.core` | `_src/empirical.py`, `_src/utils/rules.py` |
| 0.9+ | `jax.util` module deleted | `_src/empirical.py` (`safe_map`, `safe_zip`) |
| 0.10+ | `jax.interpreters.ad.zeros_like_p` no longer re-exported | `_src/utils/rules.py` |
| 0.9+ | `jax.lib.xla_client` removed (breaks `tf2jax` → `experimental` import) | `__init__.py` |

## Patches applied

| File | Change |
|---|---|
| `neural_tangents/__init__.py` | `from . import experimental` wrapped in `try/except ImportError` (TF backend optional) |
| `_src/empirical.py` | Added `from jax.extend import core as core_ext`; `Jaxpr/JaxprEqn/Literal/Var` imports redirected to `jax.extend.core`; `core.Primitive`/`core.Var` use sites at lines 2253, 2284 changed to `core_ext.*`; `jax.util.safe_map/safe_zip` → `jax._src.util.safe_map/safe_zip` |
| `_src/utils/rules.py` | `Jaxpr/JaxprEqn/Literal/Primitive/Var` imports redirected to `jax.extend.core`; `jax.interpreters.ad.zeros_like_p` → `jax._src.ad_util.zeros_like_p` |

## Latent runtime risks (NOT patched)

These code sites still reference removed APIs but are only reachable under
specific runtime conditions. They do **not** break import.

- `_src/empirical.py:2269` `core.lattice_join` — only inside
  `if jax.config.jax_enable_checks:`. Safe as long as
  `JAX_ENABLE_CHECKS=1` is not set.
- `_src/empirical.py:2284` `core.DShapedArray` — only used for dynamic
  shape values. Safe for static-shape NTK computation.

## Verification

Smoke-tested with:

- `nt.stax.serial(...)` analytic kernel (`nngp`, `ntk`)
- `nt.empirical_ntk_fn(haiku_model, vmap_axes=0)` on GPU
- Reproducing `figure_5.py` from
  https://github.com/Ortiz-Jimenez/inr_dictionaries
  (84 PDFs, 7 INR architectures, NTK eigendecomposition over 4096-pixel grid)
