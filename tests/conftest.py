from hypothesis import settings

# Same generated examples on every run, so a build cannot pass once and fail later.
settings.register_profile("deterministic", derandomize=True, deadline=None, max_examples=500)
settings.load_profile("deterministic")
