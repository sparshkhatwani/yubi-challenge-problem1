# Problem 1: High-Precision Bond Pricing Engine

Candidate Name: Sparsh Khatwani
Institution & Roll Identifier: VIT Bhopal | 23BCE10090
GitHub Repository Link: https://github.com/sparshkhatwani/yubi-challenge-problem1
Target Commit Hash: d6d039e1e80c85ed1d6acdda72ed40aa62911186

## 1. Problem Definition

A bond's price depends on its contract: day counts, holidays, stubs, coupons and repayments. One wrong convention gives a plausible but wrong number. The engine must price from market data, deterministically and fast, estimate how demand responds to price, and fail loudly on input it cannot price.

## 2. Solution Approach with Use Case

Use case: structuring a new issue.

1. Describe the term sheet (JSON, web form or Python).
2. Generate cash flows; get price, yield, accrued interest and risk.
3. Bootstrap a curve from quotes; measure spread and key-rate risk.
4. Reprice a portfolio in batch on each market update.
5. Ask which price and yield sell a target quantity.

Trade-offs:

- **Strict over lenient:** unknown fields, percentage-style rates and uncovered calendar years are rejected.
- **Prepare once, reprice often:** conventions stay in readable Python; discounting is compiled.
- **Explainable:** regression, not machine learning.
- **QuantLib only tests the engine**, so agreement is independent evidence.

## 3. User Interface Design

One web page: term-sheet form with examples, price, risk, cash flows, zero-rate chart and demand pricing with warnings. CLI and JSON API share its service layer.

## 4. System Architecture & Technical Approach

Flow: term sheet → schedule → cash flows → (amounts, times) → discounting, risk, solving.

- **Price:** dirty = Σ CF_i (1 + y/m)^(−m t_i), street convention on contractual dates; clean = dirty − accrued. Continuous compounding is optional.
- **Yield:** Newton with analytic derivative; bisection if it leaves the domain or stalls.
- **Curve:** one node per quote, log-linear discount factors (flat forwards).
- **Risk:** analytic duration, convexity and DV01; curve shifts for effective and key-rate measures; z-spread.
- **Demand:** ln Q = a + b·x (x = ln P or P), two-stage least squares when an instrument is given, seeded bootstrap intervals.
- **Batch:** all cash flows in flat NumPy arrays with offsets (contiguous memory), solved by Numba across threads.

## 5. Invariants, Concurrency & Edge Conditions

Invariants, tested:

- Repaid principal equals face; clean + accrued = dirty.
- Price falls as yield rises; yield recovers its price.
- Bootstrapped curves reprice every input quote.
- Amortizing bond = sum of its slices.
- Results are bit-identical across thread counts.

Concurrency: each thread writes only its own bond; a lock guards Numba's thread pool; a bad price flags only its row.

Adversarial tests: 1,500 random term sheets and 2,000 damaged requests per build must give a consistent result or a clear error. Also leap days, month ends, long stubs, extreme prices, negative rates and oversized requests.

QuantLib comparisons cover day counts, calendars, schedules, prices, yields, duration and bootstrapping, not floating coupons, z-spread or key-rate risk.

## 6. Empirical Benchmarks & Performance Metrics

i5-13500H (16 threads), Docker on WSL2, Python 3.12, seeded synthetic data (`benchmarks/RESULTS.md`).

| Measure | Result |
|---|---|
| One bond price, p50 / p99 | 0.28 / 0.64 ms |
| 10,000 yields, prepared, p50 / p99 | 2.5 / 2.8 ms |
| 100,000 prices / yields, p50 | 4.6 / 24 ms |
| Preparing 10,000 bonds | 2.9 s |
| Largest QuantLib price gap (2,000 30/360 bonds) | 1.2e-12 |
| Largest yield round-trip error | 7.2e-13 |
| Demand interval coverage, 95% stated | 94.3% |

Thread speed-up levels off near 3.7×. Including bond construction, QuantLib is faster (214 vs 588 ms, 2,000 bonds). Prepared repricing favours this engine (0.9 vs 168 ms), though QuantLib is called singly from Python.

## 7. Trade-Off Analysis & Scalability Limits

- **Memory for speed:** packed arrays use 16 bytes per cash flow.
- **float64, not Decimal:** enables compilation; errors above are far below a tick.
- **Duplicated solver** (scalar and compiled), held together by parity tests.
- **Standard-library server:** no extra dependencies, but no authentication or rate limiting.

At 10× (100,000 bonds), preparation is the bottleneck: about 29 s, extrapolated. Fix: cache prepared bonds, split preparation across processes, then compile schedule generation. Serve with stateless worker processes, since the lock serializes batches within one.

Not supported: next-to-last coupon date, ex-coupon periods, separate projection curve, built-in Indian holidays (loadable from CSV), US one-off closures.

## 8. AI Assistance Audit Log

Tool: Claude Code (Claude Sonnet 5.5) wrote the code, tests and documentation, directed step by step.

Flawed AI logic: with an instrument, the demand curve shape was chosen by errors against the **observed** price, rewarding the biased fit two-stage least squares exists to correct. Tests passed because they fixed the shape; review found it. Fix: compare shapes on the instrument-predicted price.

Others: quadratic schedule generation (profiling) and an adjusted-accrual crash (random testing). See `AI_LOG.md`.
