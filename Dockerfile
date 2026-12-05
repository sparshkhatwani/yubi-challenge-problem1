FROM python:3.12.8-slim-bookworm@sha256:2199a62885a12290dc9c5be3ca0681d367576ab7bf037da120e564723292a2f0

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src \
    NUMBA_CACHE_DIR=/tmp/numba \
    PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_ROOT_USER_ACTION=ignore
WORKDIR /app

# Every package must match a locked hash and come as a prebuilt wheel, so nothing
# is compiled from source. Retries cover a flaky network.
COPY requirements.txt .
RUN pip install --no-cache-dir --require-hashes --only-binary=:all: \
    --retries 5 --timeout 60 -r requirements.txt

COPY pyproject.toml ./
COPY src ./src
COPY tests ./tests
COPY data ./data
COPY benchmarks ./benchmarks

# Nothing at run time needs to be root or to write into /app.
USER 10001:10001

CMD ["sh", "-c", "python -m pytest -q -p no:cacheprovider && python -m bondengine"]
