"""
LOBSTER data layer.

LOBSTER ships two row-aligned CSVs per ticker-day. Row i of the orderbook file
is the state of the book immediately AFTER the event described by row i of the
message file. We use the level-1 files, which contain exactly the events that
touched the best bid or best ask: precisely the dynamics the model describes.

Message columns : time, type, order_id, size, price, direction
  type 1 = new limit order        -> a birth  (rate lambda)
  type 2 = partial cancellation   -> a death  (rate theta * n)
  type 3 = total deletion         -> a death  (rate theta * n)
  type 4 = execution, visible     -> a death  (rate mu)
  type 5 = execution, hidden      -> not a queue event (hidden liquidity)
  type 7 = trading halt           -> discarded
  direction  1 = buy  side (bid queue), -1 = sell side (ask queue)

Orderbook columns (level 1): ask_price, ask_size, bid_price, bid_size
Prices are in dollars * 10000. Unoccupied levels are +/- 9999999999.
"""

import numpy as np
import pandas as pd
from pathlib import Path

import os
# Folder holding the LOBSTER sample CSVs; override with the LOBSTER_DIR environment variable.
UPLOADS = Path(os.environ.get("LOBSTER_DIR", "data"))
TICKERS = ["AAPL", "AMZN", "GOOG", "INTC", "MSFT"]
STAMP = "2012-06-21_34200000_57600000"
DUMMY = 9999999999


def load(ticker):
    """Load and align the message and orderbook files for one ticker."""
    folder = UPLOADS / f"LOBSTER_SampleFile_{ticker}_2012-06-21_1"
    msg = pd.read_csv(folder / f"{ticker}_{STAMP}_message_1.csv",
                      header=None,
                      names=["time", "type", "order_id", "size", "price", "dir"])
    ob = pd.read_csv(folder / f"{ticker}_{STAMP}_orderbook_1.csv",
                     header=None,
                     names=["ask_p", "ask_q", "bid_p", "bid_q"])
    n = min(len(msg), len(ob))
    msg, ob = msg.iloc[:n].reset_index(drop=True), ob.iloc[:n].reset_index(drop=True)
    df = pd.concat([msg, ob], axis=1)

    # drop halts and rows where either side of the book is empty
    df = df[df["type"] != 7]
    df = df[(df["ask_p"].abs() < DUMMY) & (df["bid_p"].abs() < DUMMY)]
    df = df[(df["ask_q"] > 0) & (df["bid_q"] > 0)]

    # keep regular trading hours only, dropping the first and last 10 minutes
    # where the auction mechanics make the continuous-trading model invalid
    df = df[(df["time"] >= 34200 + 600) & (df["time"] <= 57600 - 600)]
    df = df.reset_index(drop=True)

    df["mid"] = (df["ask_p"] + df["bid_p"]) / 2.0
    df["spread_ticks"] = (df["ask_p"] - df["bid_p"]) / 100.0   # tick = $0.01 = 100 units
    df["imb"] = (df["bid_q"] - df["ask_q"]) / (df["bid_q"] + df["ask_q"])
    return df


def next_mid_move(mid):
    """
    For each row i, the sign of the next change in the mid price.

    Scanning backwards once is O(n): if the mid at i+1 differs from the mid at
    i then the next move is known immediately, otherwise it is whatever the
    next move was at i+1.
    """
    n = len(mid)
    out = np.zeros(n, dtype=np.int8)
    nxt = 0
    for i in range(n - 2, -1, -1):
        if mid[i + 1] != mid[i]:
            nxt = 1 if mid[i + 1] > mid[i] else -1
        out[i] = nxt
    return out


def race_sample(df):
    """
    Extract independent 'races'.

    The model describes a race: starting from a book state, which queue empties
    first. The natural sample is therefore the state just after each mid-price
    change (the starting grid of the next race) paired with the direction of the
    following change. Consecutive races share no events, so these observations
    are far closer to independent than using every row.
    """
    mid = df["mid"].to_numpy()
    change = np.flatnonzero(np.diff(mid) != 0) + 1   # first row at each new mid
    if len(change) < 3:
        return pd.DataFrame()
    starts = change[:-1]
    ends = change[1:]
    direction = np.sign(mid[ends] - mid[starts]).astype(np.int8)
    out = pd.DataFrame({
        "bid_q": df["bid_q"].to_numpy()[starts],
        "ask_q": df["ask_q"].to_numpy()[starts],
        "imb": df["imb"].to_numpy()[starts],
        "spread_ticks": df["spread_ticks"].to_numpy()[starts],
        "up": (direction > 0).astype(np.int8),
        "t0": df["time"].to_numpy()[starts],
    })
    return out[direction != 0]


def summarise(ticker):
    df = load(ticker)
    races = race_sample(df)
    ev = df["type"].value_counts()
    price = df["mid"].mean() / 1e4

    # average event size, used to convert share counts into model 'units'
    unit = df.loc[df["type"].isin([1, 2, 3, 4]), "size"].mean()

    return {
        "ticker": ticker,
        "price": price,
        "tick_rel_bp": 1e4 * 0.01 / price,        # tick size in basis points of price
        "n_events": len(df),
        "n_races": len(races),
        "mean_spread_ticks": df["spread_ticks"].mean(),
        "frac_spread_1tick": float((df["spread_ticks"] <= 1.0001).mean()),
        "mean_bid_q": df["bid_q"].mean(),
        "mean_ask_q": df["ask_q"].mean(),
        "unit_size": unit,
        "queue_units": 0.5 * (df["bid_q"].mean() + df["ask_q"].mean()) / unit,
        "n_limit": int(ev.get(1, 0)),
        "n_partcancel": int(ev.get(2, 0)),
        "n_delete": int(ev.get(3, 0)),
        "n_exec": int(ev.get(4, 0)),
        "n_hidden": int(ev.get(5, 0)),
    }, df, races


if __name__ == "__main__":
    rows = []
    for t in TICKERS:
        s, df, races = summarise(t)
        rows.append(s)
        print(f"{t}: {len(df):,} events, {len(races):,} races")
    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).to_string(index=False))
