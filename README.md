# Yubi Engineering Campus Challenge: Problem 1

**High-Precision Bond Pricing Engine** — deterministic pricing, yield, curve,
risk and demand analytics for fixed, zero-coupon, floating and amortizing bonds.

Candidate: Sparsh Khatwani, VIT Bhopal, 23BCE10090. Write-up:
[SUBMISSION.md](SUBMISSION.md).

## Run (one command)

Requires only Docker.

```bash
docker build -t yubi-bondengine . && docker run --rm yubi-bondengine
```

In Windows PowerShell 5.1, which does not support `&&`:

```powershell
docker build -t yubi-bondengine .; if ($?) { docker run --rm yubi-bondengine }
```

Or, if `make` is installed: `make run`.

This builds the image from hash-pinned dependencies, runs the test suite, then
runs a demo on the synthetic sample data. The first build needs network access to
download dependencies; running the image does not.

The first build downloads about 150 MB (base image and wheels). Excluding the
download, build and run take about a minute, so finishing within three minutes
needs roughly 10 Mbit/s or more.

## Execution flow

```
term sheet (JSON / form / Python)
   │  termsheet.py       validate
   ▼
schedule.py              coupon periods, stubs, reference periods
cashflows.py             dated interest and principal   ← calendars.py, daycount.py
   ▼
pricing.py               (amounts, times, accrued) → price, yield   ← solver.py
   ├── batch.py          many bonds, compiled and multi-threaded
   ├── risk.py           duration, convexity, DV01, key rates, z-spread
   ├── curve.py          bootstrap from market quotes
   └── demand.py         price elasticity → price and yield that sell a quantity
   ▼
service.py               one layer behind the CLI, the API and the web page
```

## Web UI and API

```bash
docker run --rm -p 127.0.0.1:8000:8000 yubi-bondengine python -m bondengine serve --host 0.0.0.0
```

Open http://localhost:8000. The server has no authentication or TLS, so keep it
on your own machine.

| Route | Body |
|---|---|
| `POST /api/price` | `term`, `settlement`, one of `yield` or `clean_price`; optional `compounding`, `index_rate` |
| `POST /api/curve` | optional `market`, `term`, `clean_price` |
| `POST /api/demand` | `term`, `settlement`, `quantity`; optional `observations`, `use_instrument` |
| `POST /api/batch` | `bonds`, `settlement`, one of `yields` or `clean_prices` |

Rates are decimals (`0.07` is 7%).

## Command line

The same requests work without a server. `price`, `curve`, `demand` and `batch`
take a JSON file, or `-` for standard input:

```bash
docker run --rm -i yubi-bondengine python -m bondengine price - < data/sample_request.json
```

## Term sheet fields

Only `issue_date` and `maturity_date` are required.

| Field | Default | Values |
|---|---|---|
| `coupon_type` | `fixed` | `fixed`, `zero`, `floating` |
| `coupon_rate` | 0 | fixed bonds |
| `spread`, `floor`, `cap`, `fixing_lag_days` | 0, none, none, 2 | floating bonds |
| `face` | 100 | |
| `frequency` | 2 | 1, 2, 3, 4, 6, 12 |
| `day_count` | `30/360 US` | `30E/360`, `ACT/360`, `ACT/365F`, `ACT/ACT ISDA`, `ACT/ACT ICMA` |
| `calendar` | `weekends only` | `TARGET`, `US government bond` |
| `business_day_convention` | `following` | `unadjusted`, `modified following`, `preceding`, `modified preceding` |
| `adjust_accrual` | `false` | accrue between adjusted dates |
| `eom` | `false` | end-of-month rule |
| `stub` | `short front` | `long front`, `short back`, `long back` |
| `first_coupon_date` | none | |
| `amortization` | none | `[[coupon date, principal], ...]` |

Custom holiday calendars (for example India) load from a CSV file with a `date`
column through `Calendar.from_csv`.

## Conventions

- A cash flow belongs to the buyer if it is paid after settlement.
- Yields follow street convention: times are measured on contractual dates.
- The last coupon period is compounded, not treated with simple interest.
- Prices are in the units of the original face value.
- Curve time is ACT/365F; discount factors are interpolated log-linearly.
- 30/360 US applies the end-of-February rules only when `eom` is set.
- The US calendar keeps the market open when Good Friday is the first Friday of
  the month. This matches QuantLib for 2004–2035 and is a pattern, not a rule.

## Tests and benchmarks

The default run includes the tests. To run them alone, or the benchmarks:

```bash
docker run --rm yubi-bondengine python -m pytest -q -p no:cacheprovider
docker run --rm yubi-bondengine python benchmarks/run.py
```

Measured results are in [benchmarks/RESULTS.md](benchmarks/RESULTS.md).

## Layout

| Path | Contents |
|---|---|
| `src/bondengine/` | Engine source |
| `tests/` | Unit, property, invariant, parity and API tests |
| `benchmarks/` | Benchmark suite and measured results |
| `data/` | Synthetic sample market, demand and bond data |
| `scripts/` | Generator for the synthetic demand data |
| `requirements.txt` | Hash-pinned lockfile generated from `requirements.in` |
| `SUBMISSION.md` | Technical write-up |
| `AI_LOG.md` | Real AI mistakes found during the build, and their fixes |
