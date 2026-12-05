"""Model-independent realized-volatility helpers.

Forward realized volatility (protocol §6, S3):

    RV_fwd(t) = sqrt(252) * sd(log_return over t+1, ..., t+window), ddof = 1

The window covers the next `window` trading rows of the underlying table. Dates
without a complete forward window (the last `window` rows, or a window with a
missing return) get NaN. Only information after t enters RV_fwd(t), so pairing
it with a state known at t is a prospective comparison.
"""

import numpy as np
import pandas as pd

WINDOW = 21
TRADING_DAYS = 252


def forward_realized_vol(underlying: pd.DataFrame, window: int = WINDOW,
                         trading_days: int = TRADING_DAYS) -> pd.Series:
    """Annualized realized volatility over the next `window` returns, indexed by date."""
    table = underlying.sort_values("date")
    returns = pd.Series(table["log_return"].to_numpy(dtype=float), index=table["date"].to_numpy())
    # Reverse, take a trailing rolling sd (rows t..t+window-1), restore order, then
    # shift by one row so the window starts the day after t.
    backward = returns.iloc[::-1].rolling(window, min_periods=window).std(ddof=1).iloc[::-1]
    forward = backward.shift(-1) * np.sqrt(trading_days)
    forward.name = f"forward_realized_vol_{window}d"
    forward.index.name = "date"
    return forward
