from hypothesis import settings

# Same generated examples on every run, so a build cannot pass once and fail later.
# No example database either: the container's code directory is read-only to it.
settings.register_profile(
    "deterministic", derandomize=True, deadline=None, max_examples=500, database=None
)
settings.load_profile("deterministic")
