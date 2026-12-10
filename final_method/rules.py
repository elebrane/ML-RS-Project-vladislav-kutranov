"""Rule scores reproducible from the feature rows (higher = earlier in the list)."""
import numpy as np

def latest_buy(r):
    """Starter's Latest buy: own assets by latest Buy date, then all-time popularity."""
    return np.where(r.own.to_numpy() == 1, 1e9 - r.last_age.fillna(0).to_numpy(), r.a_pop.to_numpy())

def lb_tail(r, tail):
    """Own block in Latest-buy order, tail ordered by `tail` (rank array, lower is better)."""
    return np.where(r.own.to_numpy() == 1, 1e9 - r.last_age.fillna(0).to_numpy(), -np.asarray(tail, float))
