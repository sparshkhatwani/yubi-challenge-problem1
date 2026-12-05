# Yubi Engineering Campus Challenge: Problem 1

High-Precision Bond Pricing Engine.

## Run (one command)

```bash
docker build -t yubi-bondengine . && docker run --rm yubi-bondengine
```

In Windows PowerShell 5.1, which does not support `&&`:

```powershell
docker build -t yubi-bondengine .; if ($?) { docker run --rm yubi-bondengine }
```

Or, if `make` is installed: `make run`.

This builds the image from hash-pinned dependencies, runs the test suite and
runs the demo.

## Web UI and API

```bash
docker run --rm -p 127.0.0.1:8000:8000 yubi-bondengine python -m bondengine serve --host 0.0.0.0
```

Open http://localhost:8000. The API has no authentication, so keep it on your own
machine.

| Route | Body |
|---|---|
| `POST /api/price` | `term`, `settlement`, one of `yield` or `clean_price` |
| `POST /api/curve` | optional `market`, `term`, `clean_price` |
| `POST /api/demand` | `term`, `settlement`, `quantity`, optional `observations` |
| `POST /api/batch` | `bonds`, `settlement`, one of `yields` or `clean_prices` |

Rates are decimals (`0.07` is 7%). The same requests work on the command line:
`python -m bondengine price request.json`.

## Benchmarks

```bash
docker run --rm yubi-bondengine python benchmarks/run.py
```

Takes about 20 seconds once the image is built. Measured results are in
[benchmarks/RESULTS.md](benchmarks/RESULTS.md). It is not part of the default run.

## Layout

| Path | Contents |
|---|---|
| `src/bondengine/` | Engine source |
| `tests/` | Automated tests |
| `benchmarks/` | Benchmark suite and measured results |
| `data/` | Synthetic sample market and demand data |
| `requirements.txt` | Hash-pinned lockfile generated from `requirements.in` |
| `SUBMISSION.md` | Technical write-up |
| `AI_LOG.md` | Real AI mistakes found during the build, and their fixes |
