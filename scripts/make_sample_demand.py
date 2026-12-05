"""Generate data/sample_demand.csv: synthetic, with price correlated with demand."""

from pathlib import Path

import numpy as np

TRUE_ELASTICITY = -25.0

rng = np.random.default_rng(2026)
cost = rng.normal(0, 1, 200)  # issuer funding cost: moves price, not demand
shock = rng.normal(0, 1, 200)  # unobserved demand: moves both
price = np.round(100 + 0.8 * cost + 0.5 * shock + rng.normal(0, 0.2, 200), 4)
log_quantity = np.log(500) + TRUE_ELASTICITY * np.log(price / 100) + 0.12 * shock
quantity = np.round(np.exp(log_quantity + rng.normal(0, 0.03, 200)), 3)

target = Path(__file__).parents[1] / "data" / "sample_demand.csv"
with open(target, "w", newline="\n") as out:
    out.write("price,quantity,instrument\n")
    out.writelines(f"{p},{q},{c:.4f}\n" for p, q, c in zip(price, quantity, cost))
