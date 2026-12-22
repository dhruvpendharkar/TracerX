# Contributing

Bug reports, benchmarks on other hardware and pull requests are all welcome.

## Setup

```bash
git clone https://github.com/dhruvpendharkar/TracerX.git
cd TracerX
pip install -e ".[dev]"
pytest
```

Tests that need an NVIDIA GPU are skipped without one. If you change anything under
`tracerx/kernels/`, please run the full suite on a GPU and say which one you used.

## Guidelines

- Test numerical code against a direct calculation, not against saved output. The
  leave-one-out tests in `tests/test_estimators.py` are examples.
- For performance changes, include before and after results from
  `python benchmarks/profile_gpu.py`, along with your GPU, PyTorch and Triton versions.
- Set `input_precision` explicitly in every `tl.dot` call. The default loses accuracy.

## Good places to start

- **Benchmark other GPUs.** The tile sizes are tuned only on an RTX A6000.
- **Add Matérn kernels.** They need the same distances with a different function applied.
- **Refresh the benchmarks.** They predate block padding and the Cholesky-based XNysTrace.
