# Benchmark results

## Environment

- CPU: 13th Gen Intel(R) Core(TM) i5-13500H, 16 logical processors
- OS: Linux-6.6.87.2-microsoft-standard-WSL2-x86_64-with-glibc2.36
- Python 3.12.8, NumPy 2.5.5, Numba 0.68.1, QuantLib 1.44 (reference only)

## Start-up cost

- First call of the three kernels: 1.551 s (compiled during this call)
- Second call: 1.574 ms

## One bond at a time (2000 bonds, cash flows included)

| Operation | p50 ms | p95 ms | p99 ms |
|---|---|---|---|
| Price from yield | 0.28 | 0.49 | 0.64 |
| Yield from price | 0.31 | 0.54 | 0.70 |
| Curve bootstrap, 7 quotes | 0.94 | 1.17 | 1.48 |

## Preparation (pure Python, once per settlement date)

- 10,000 bonds, 315,216 cash flows: 2.87 s (3,486 bonds/s), plus 0.04 s to pack

## Batch repricing, 16 threads

Portfolios above 10,000 repeat the same bonds.

| Bonds | Operation | p50 ms | p95 ms | p99 ms | bonds/s at p50 |
|---|---|---|---|---|---|
| 1,000 | price | 0.50 | 0.60 | 0.68 | 1,990,440 |
| 1,000 | yield | 0.71 | 0.87 | 1.33 | 1,399,342 |
| 1,000 | risk | 0.51 | 0.58 | 0.71 | 1,969,526 |
| 10,000 | price | 0.90 | 1.13 | 1.26 | 11,107,995 |
| 10,000 | yield | 2.47 | 2.65 | 2.78 | 4,044,782 |
| 10,000 | risk | 1.02 | 1.42 | 1.46 | 9,762,517 |
| 100,000 | price | 4.63 | 6.04 | 6.25 | 21,583,332 |
| 100,000 | yield | 24.34 | 26.60 | 32.82 | 4,109,260 |
| 100,000 | risk | 6.48 | 7.55 | 7.73 | 15,435,771 |

## Thread scaling, 10,000 bonds, yield solving

| Threads | p50 ms | Speed-up |
|---|---|---|
| 1 | 8.86 | 1.00x |
| 2 | 4.94 | 1.79x |
| 4 | 3.22 | 2.75x |
| 8 | 2.87 | 3.08x |
| 16 | 2.42 | 3.67x |

## Accuracy and determinism (5,000 bonds)

- Solver failures: 0
- Largest yield round-trip error: 7.2e-13
- Largest price round-trip error (face 100): 3.0e-10
- Distinct output hashes over 60 runs on 1, 2 and 16 threads: 1

## Against QuantLib (2,000 fixed semi-annual 30/360 bonds)

- Largest clean-price difference (face 100): 1.2e-12

| Yield solving, all bonds | This engine | QuantLib from Python |
|---|---|---|
| Bonds already built | 0.9 ms | 168.2 ms |
| Including building them | 588 ms | 214 ms |

Not a like-for-like language comparison: this engine solves in parallel; QuantLib is called one bond at a time through its Python wrapper.

## Calibration of the demand interval (1,000 simulated datasets of 80)

| Stated confidence | Observed coverage |
|---|---|
| 80% | 78.2% |
| 90% | 88.6% |
| 95% | 94.3% |

Total run time: 21 s

## How to read these

- Run in Docker (WSL2) on a Windows laptop on AC power, 5 December 2026. The
  report above is one complete run, saved unedited.
- Repeatability: in two consecutive runs, median batch times up to 10,000 bonds
  agreed within a few percent. At 100,000 bonds they differed by about 30%
  (price 3.6 and 4.6 ms; yield 19.2 and 24.3 ms), so quote the slower figure.
- Preparation is the bottleneck. Including bond construction, QuantLib is
  faster than this engine. The speed advantage applies to repricing a portfolio
  that has already been prepared.
- The CPU mixes performance and efficiency cores, which limits thread scaling.
