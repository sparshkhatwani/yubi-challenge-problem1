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

## Layout

| Path | Contents |
|---|---|
| `src/bondengine/` | Engine source |
| `tests/` | Automated tests |
| `data/` | Synthetic sample market and demand data |
| `requirements.txt` | Hash-pinned lockfile generated from `requirements.in` |
| `SUBMISSION.md` | Technical write-up |
| `AI_LOG.md` | Real AI mistakes found during the build, and their fixes |
