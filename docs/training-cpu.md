# CPU training benchmarks

The benchmark uses 150,000 deterministic synthetic station-days across 600
stations. It excludes data acquisition, Zarr sampling and artifact publication.
These timings describe this workload and host. Repeat the measurements before
tuning a substantially larger dataset or a different CPU.

The test host was an Intel Core i7-11800H with eight cores and 16 hardware
threads. The environment used Python 3.14.10, XGBoost CPU 3.4.1, scikit-learn
1.9.1, NumPy 2.5.4 and pandas 3.0.6. Each configuration runs in a fresh Linux
process. Peak RSS includes the interpreter, data and models. Runs are sequential
and the second pass reverses the order.

## Individual fits

Run from the repository root with the correction dependencies installed.

```sh
uv run --frozen --extra correction python scripts/benchmark_training.py
```

Each row reports mean wall time in seconds across two runs and the higher
peak RSS. The three XGBoost fits use 400 trees. The precipitation amount
regressor uses the 67,222 wet observations. The seasonal regressor runs
150 iterations. Timings cover fitting alone.

| Threads | Temperature | Wet day | Amount | Seasonal | Total | Peak RSS (MiB) |
| ------: | ----------: | ------: | -----: | -------: | ----: | -------------: |
|       1 |       2.836 |   4.095 |  2.008 |    0.740 | 9.680 |            335 |
|       2 |       1.821 |   2.415 |  1.280 |    0.664 | 6.180 |            350 |
|       4 |       1.166 |   1.539 |  0.849 |    0.660 | 4.212 |            359 |
|       8 |       0.807 |   1.172 |  0.709 |    0.627 | 3.314 |            360 |
|      16 |       1.213 |   1.616 |  1.034 |    0.774 | 4.637 |            358 |

Eight threads gave the shortest total time, 28.5% below 16 threads.
The automatic limit of eight follows this result. Smaller CPU allocations
lower the automatic limit.

## Five-fold station cross-validation

```sh
uv run --frozen --extra correction python scripts/benchmark_training.py --repeats 1 --cv 1x8 2x4 4x2 2x8 4x4 1x16
uv run --frozen --extra correction python scripts/benchmark_training.py --repeats 1 --cv 4x4 2x8 2x4 1x8
```

Each trial runs temperature followed by precipitation, including interpolation,
training, threshold selection and prediction on held-out stations. The five
folds require five temperature fits and 20 precipitation fits, including
fallback models. Only folds within the same variable run concurrently.

| Jobs × threads | First run (s) | Second run (s) | Mean (s) | Peak RSS (MiB) |
| -------------- | ------------: | -------------: | -------: | -------------: |
| 1 × 8          |         20.81 |          20.28 |    20.55 |            356 |
| 2 × 4          |         20.30 |          18.39 |    19.34 |            440 |
| 4 × 2          |         20.96 |              — |        — |            559 |
| 2 × 8          |         19.92 |          20.69 |    20.30 |            434 |
| 4 × 4          |         18.15 |          17.56 |    17.86 |            543 |
| 1 × 16         |         32.41 |              — |        — |            360 |

The second pass repeated the four fastest configurations. Four jobs with
four threads each cut mean CV time by 13% relative to one job with eight
threads, while the highest observed RSS rose by 53%. Each active fold needs
its own training subset and models. For this reason automatic selection keeps
one fold active. With sufficient memory, try `--jobs 4 --threads 4` and measure
on your own data. The observed memory figures do not predict the peak for a
full multi-year archive.

Within each benchmark mode the prediction digests matched across all trials.
Individual fits check predictions on the training rows. CV checks predictions
on held-out stations. Neither experiment measures model quality on real weather
data or end-to-end training time with storage I/O.
