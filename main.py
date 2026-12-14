#!/usr/bin/env python3
"""Conservative breadth-first paper bot for the pumpfun-replay harness.

Wire contract (agent-fun/replay/v2): the harness sends one ``hello`` line,
then ``batch`` lines (seq, slot, events, marks, fills, account) on stdin,
and finally ``done``. For every batch this bot answers exactly one reply
line on stdout: {"type": "reply", "seq": <seq>, "orders": [...]}. Buy
orders carry quote_lamports, sell orders carry token_amount, both as
decimal strings with a unique client_id and max_slippage_bps. Nothing
reads the clock, the network, or any randomness, so two runs over the
same tape emit byte-identical orders for every slot.

Strategy in one paragraph: most fresh bonding curves die, and each round
trip pays curve fees on both sides, so capital preservation beats
activity. A coin only earns a real ticket when many distinct buyers have
already pushed its real SOL reserve into a meaningful band without the
price having run away, recent buy flow still dominates sell flow (but is
not so one-sided that entry is the local top), no single wallet dominates
the buying, and the creator has not sold. A second, tiny-stake tier only
fills the minimum-activity bar (round trips on at least 20 coins) at a
paced rate, so meeting the bar never forces large bets on weak coins.
Exits are mechanical: hard stop, partial take-profit, trailing exit once
a trade has paid, stall/flow/time exits that recycle slots. Each mint is
traded at most once and concurrent positions are capped well below the
harness limit, keeping drawdown shallow on 10 SOL of paper capital.
"""

import json
import sys
from collections import deque

LAMPORTS = 1_000_000_000
WINDOW_SLOTS = 54_000          # ~6 hours of slots
FLOW_WINDOW = 360              # trailing flow window, in slots
TARGET_TRIPS = 26              # guardrail needs 20 distinct coins
MAX_CONCURRENT = 6             # own cap, below the harness cap
MIN_STAKE_SOL = 0.02           # safely above the 0.01 SOL round-trip bar
BUY_SLIPPAGE_BPS = 800
SELL_SLIPPAGE_BPS = 2_500      # exits matter more than price precision
FEE_KEEP = 0.9875              # ~1.25% curve fees on the sell estimate

# Tier A: the quality pattern, real (but still small) size.
# Tier B: tiny filler, only while round-trip pace trails the bar.
TIER_A = dict(min_age=90, max_age=900, min_trades=35, min_buyers=28,
              min_real=12.0, max_real=70.0, min_rise=1.4, max_rise=7.0,
              min_ratio=0.85, max_ratio=4.5, max_share=0.32, stake=0.18)
TIER_B = dict(min_age=45, max_age=2_400, min_trades=18, min_buyers=10,
              min_real=3.0, max_real=70.0, min_rise=1.1, max_rise=5.0,
              min_ratio=0.9, max_ratio=3.2, max_share=0.42, stake=0.025)

HARD_STOP = 0.84               # est. value/cost at or below: out
TAKE_PROFIT = 1.50             # sell half at this multiple
TRAIL_ARM = 1.25               # trailing exit arms at this peak multiple
TRAIL_KEEP = 0.90              # sell if value falls to this share of peak
SOFT_TIME = 600                # held this long without paying: out
SOFT_MULTIPLE = 1.05
HARD_TIME = 2_400              # absolute max hold, in slots
STALL_SLOTS = 360              # no trades for this long while held: out
FLOW_EXIT_RATIO = 0.55         # recent flow flipped hard against us


def _int(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


class Coin:
    """Per-mint tape summary built from Create/Trade/Complete events."""

    __slots__ = ("mint", "creator", "created_slot", "complete", "trades",
                 "buyers", "buy_by_wallet", "total_buy_sol", "ticks",
                 "vq", "vt", "real_q", "first_price", "last_price",
                 "last_trade_slot", "creator_sold", "entered",
                 "entry_slot", "peak_multiple", "took_profit",
                 "sell_pending")

    def __init__(self, mint):
        self.mint = mint
        self.creator = None
        self.created_slot = None
        self.complete = False
        self.trades = 0
        self.buyers = set()
        self.buy_by_wallet = {}
        self.total_buy_sol = 0.0
        self.ticks = deque()   # (slot, buy_sol, sell_sol), recent only
        self.vq = 0            # virtual quote reserves (lamports)
        self.vt = 0            # virtual token reserves
        self.real_q = 0        # real quote reserves (lamports)
        self.first_price = 0.0
        self.last_price = 0.0
        self.last_trade_slot = -1
        self.creator_sold = False
        self.entered = False
        self.entry_slot = -1
        self.peak_multiple = 0.0
        self.took_profit = False
        self.sell_pending = False

    def price(self):
        return self.vq / self.vt if self.vt > 0 else 0.0

    def recent_flow(self, slot):
        buy = sell = 0.0
        for tick_slot, tick_buy, tick_sell in self.ticks:
            if slot - tick_slot <= FLOW_WINDOW:
                buy += tick_buy
                sell += tick_sell
        return buy, sell


class Bot:
    def __init__(self, hello):
        caps = hello.get("caps", {})
        self.max_positions = min(MAX_CONCURRENT,
                                 _int(caps.get("max_open_positions"), 6) or 6)
        self.max_orders = _int(caps.get("max_orders_per_batch"), 8) or 8
        self.cap_bps = _int(caps.get("max_order_bps_of_real_reserve"), 100)
        fees = hello.get("fees", {})
        self.tx_fee = (_int(fees.get("base_fee_lamports"))
                       + _int(fees.get("priority_fee_lamports")))
        self.capital = _int(hello.get("capital", {}).get("lamports"),
                            10 * LAMPORTS)
        self.coins = {}
        self.positions = {}    # mint -> (token_amount, cost_lamports)
        self.cash = self.capital
        self.first_slot = -1
        self.round_trips = 0
        self.order_seq = 0
        self.pending_buys = set()

    def coin(self, mint):
        found = self.coins.get(mint)
        if found is None:
            found = Coin(mint)
            self.coins[mint] = found
        return found

    def next_id(self):
        self.order_seq += 1
        return "o%d" % self.order_seq

    # ---- tape observation -------------------------------------------------
    def observe(self, batch):
        slot = _int(batch.get("slot"))
        for fill in batch.get("fills", []):
            mint = fill.get("mint")
            coin = self.coins.get(mint)
            if fill.get("side") == "buy":
                self.pending_buys.discard(mint)
                if (coin is not None and fill.get("status") == "filled"
                        and coin.entry_slot < 0):
                    coin.entry_slot = slot
            elif fill.get("side") == "sell" and coin is not None:
                coin.sell_pending = False
                if (fill.get("status") == "filled"
                        and mint not in self.positions):
                    self.round_trips += 1
        account = batch.get("account", {})
        self.cash = _int(account.get("cash_lamports"), self.cash)
        self.positions = {
            p["mint"]: (_int(p.get("token_amount")),
                        _int(p.get("cost_lamports")))
            for p in account.get("positions", []) if p.get("mint")
        }
        for mark in batch.get("marks", []):
            coin = self.coin(mark.get("mint"))
            coin.vq = _int(mark.get("virtual_quote_reserves"), coin.vq)
            coin.vt = _int(mark.get("virtual_token_reserves"), coin.vt)
            coin.real_q = _int(mark.get("real_quote_reserves"), coin.real_q)
        for event in batch.get("events", []):
            kind = event.get("event")
            coin = self.coin(event.get("mint"))
            if kind == "CreateEvent":
                coin.created_slot = _int(event.get("slot"), slot)
                coin.creator = event.get("creator") or event.get("user")
                coin.vq = _int(event.get("virtual_quote_reserves"), coin.vq)
                coin.vt = _int(event.get("virtual_token_reserves"), coin.vt)
            elif kind == "CompleteEvent":
                coin.complete = True
            elif kind == "TradeEvent":
                self._observe_trade(coin, event, slot)

    def _observe_trade(self, coin, event, slot):
        sol = _int(event.get("quote_amount")) / LAMPORTS
        coin.trades += 1
        coin.last_trade_slot = _int(event.get("slot"), slot)
        coin.vq = _int(event.get("virtual_quote_reserves"), coin.vq)
        coin.vt = _int(event.get("virtual_token_reserves"), coin.vt)
        coin.real_q = _int(event.get("real_quote_reserves"), coin.real_q)
        if event.get("is_buy"):
            user = event.get("user")
            coin.buyers.add(user)
            coin.total_buy_sol += sol
            coin.buy_by_wallet[user] = coin.buy_by_wallet.get(user, 0.0) + sol
            coin.ticks.append((coin.last_trade_slot, sol, 0.0))
        else:
            if coin.creator is not None and event.get("user") == coin.creator:
                coin.creator_sold = True
            coin.ticks.append((coin.last_trade_slot, 0.0, sol))
        while coin.ticks and slot - coin.ticks[0][0] > FLOW_WINDOW:
            coin.ticks.popleft()
        price = coin.price()
        if price > 0:
            if coin.first_price == 0:
                coin.first_price = price
            coin.last_price = price

    # ---- entry scoring ------------------------------------------------------
    def entry_score(self, coin, slot, tier):
        """Score >= 0 for an acceptable entry, else -1. Higher is stronger."""
        if coin.complete or coin.entered or coin.creator_sold:
            return -1.0
        if coin.created_slot is None:
            return -1.0
        age = slot - coin.created_slot
        if age < tier["min_age"] or age > tier["max_age"]:
            return -1.0
        if coin.trades < tier["min_trades"]:
            return -1.0
        if len(coin.buyers) < tier["min_buyers"]:
            return -1.0
        real_sol = coin.real_q / LAMPORTS
        if real_sol < tier["min_real"] or real_sol > tier["max_real"]:
            return -1.0
        if coin.first_price <= 0 or coin.last_price <= 0:
            return -1.0
        rise = coin.last_price / coin.first_price
        if rise < tier["min_rise"] or rise > tier["max_rise"]:
            return -1.0
        if slot - coin.last_trade_slot > 60:   # flow must still be live
            return -1.0
        buy_flow, sell_flow = coin.recent_flow(slot)
        if buy_flow < 1.0:
            return -1.0
        ratio = buy_flow / max(sell_flow, 0.05)
        if ratio < tier["min_ratio"] or ratio > tier["max_ratio"]:
            return -1.0
        if coin.total_buy_sol > 0 and coin.buy_by_wallet:
            biggest = max(coin.buy_by_wallet.values())
            if biggest / coin.total_buy_sol > tier["max_share"]:
                return -1.0
        breadth = min(len(coin.buyers), 60) / 60.0
        reserve = min(real_sol, 45.0) / 45.0
        rise_score = rise / 3.0 if rise <= 3 else max(0.0, 1 - (rise - 3) / 7)
        return breadth * 0.45 + reserve * 0.30 + rise_score * 0.25

    # ---- exits --------------------------------------------------------------
    def value_multiple(self, mint):
        """Rough sell-now proceeds / cost, constant-product estimate."""
        position = self.positions.get(mint)
        coin = self.coins.get(mint)
        if position is None or coin is None:
            return 0.0
        tokens, cost = position
        if tokens <= 0 or cost <= 0 or coin.vq <= 0 or coin.vt <= 0:
            return 0.0
        gross = coin.vq * tokens / (coin.vt + tokens)
        return gross * FEE_KEEP / cost

    def exit_orders(self, slot, budget):
        orders = []
        for mint in sorted(self.positions):
            if len(orders) >= budget:
                break
            coin = self.coin(mint)
            if coin.sell_pending or coin.complete:
                continue
            multiple = self.value_multiple(mint)
            if multiple > coin.peak_multiple:
                coin.peak_multiple = multiple
            held = slot - coin.entry_slot if coin.entry_slot >= 0 else 0
            buy_flow, sell_flow = coin.recent_flow(slot)
            flow_ratio = buy_flow / max(sell_flow, 0.05)

            share = 0.0
            if 0 < multiple <= HARD_STOP:
                share = 1.0
            elif not coin.took_profit and multiple >= TAKE_PROFIT:
                share = 0.5
            elif (coin.peak_multiple >= TRAIL_ARM
                  and 0 < multiple <= coin.peak_multiple * TRAIL_KEEP):
                share = 1.0
            elif held >= HARD_TIME:
                share = 1.0
            elif held >= SOFT_TIME and multiple < SOFT_MULTIPLE:
                share = 1.0
            elif (held >= STALL_SLOTS and coin.last_trade_slot >= 0
                  and slot - coin.last_trade_slot >= STALL_SLOTS):
                share = 1.0
            elif (held >= 120 and 0 < multiple < 1.2 and sell_flow > 0.4
                  and flow_ratio < FLOW_EXIT_RATIO):
                share = 1.0
            if share <= 0:
                continue
            tokens = self.positions[mint][0]
            amount = tokens if share >= 1 else tokens // 2
            if amount <= 0:
                continue
            if share < 1:
                coin.took_profit = True
            coin.sell_pending = True
            orders.append({"side": "sell", "client_id": self.next_id(),
                           "mint": mint, "token_amount": str(amount),
                           "max_slippage_bps": SELL_SLIPPAGE_BPS})
        return orders

    # ---- per-batch decision ---------------------------------------------------
    def on_batch(self, batch):
        slot = _int(batch.get("slot"))
        if self.first_slot < 0:
            self.first_slot = slot
        self.observe(batch)
        orders = self.exit_orders(slot, self.max_orders)

        committed = len(self.positions) + len(self.pending_buys)
        slots_free = self.max_positions - committed
        if slots_free <= 0 or len(orders) >= self.max_orders:
            return orders

        # Pace for the 20-coin bar: tiny filler entries only while
        # completed-plus-open round trips trail the linear schedule.
        elapsed = min(max(slot - self.first_slot, 0), WINDOW_SLOTS)
        done = self.round_trips + committed
        pace = TARGET_TRIPS * elapsed / WINDOW_SLOTS
        filler_allowed = done < pace + 2

        # Drawdown brake: if cash plus position cost has sagged well
        # below starting capital, halve stakes and drop the filler tier.
        equity_cost = self.cash + sum(cost for _, cost
                                      in self.positions.values())
        brake = equity_cost < self.capital * 0.88
        stake_scale = 0.5 if brake else 1.0

        # Late window: a fresh entry would be flattened by the harness
        # before it can pay its fees, so stop opening near the end --
        # unless the 20-coin bar is still unmet, where a tiny filler
        # ticket is cheaper than missing the guardrail.
        if elapsed > WINDOW_SLOTS - 1_200 and done >= 20:
            return orders

        candidates = []
        seen = set()
        for event in batch.get("events", []):
            if event.get("event") != "TradeEvent":
                continue
            mint = event.get("mint")
            if mint in seen or mint in self.positions:
                continue
            seen.add(mint)
            coin = self.coins.get(mint)
            if coin is None:
                continue
            score_a = self.entry_score(coin, slot, TIER_A)
            if score_a >= 0:
                candidates.append((score_a + 1.0, mint, coin, TIER_A))
            elif filler_allowed and not brake:
                score_b = self.entry_score(coin, slot, TIER_B)
                if score_b >= 0:
                    candidates.append((score_b, mint, coin, TIER_B))
        candidates.sort(key=lambda item: (-item[0], item[1]))

        free = self.cash
        for score, mint, coin, tier in candidates:
            if slots_free <= 0 or len(orders) >= self.max_orders:
                break
            cap_sol = coin.real_q * self.cap_bps // 10_000 / LAMPORTS
            wanted = tier["stake"] * stake_scale * (0.8 + (score % 1) * 0.4)
            stake_sol = min(wanted, cap_sol * 0.95)
            if stake_sol < MIN_STAKE_SOL:
                continue
            stake = int(stake_sol * LAMPORTS)
            if free < stake + self.tx_fee:
                continue
            coin.entered = True
            self.pending_buys.add(mint)
            orders.append({"side": "buy", "client_id": self.next_id(),
                           "mint": mint, "quote_lamports": str(stake),
                           "max_slippage_bps": BUY_SLIPPAGE_BPS})
            free -= stake + self.tx_fee
            slots_free -= 1
        self._prune(slot)
        return orders

    def _prune(self, slot):
        """Drop stale, never-entered coins so memory stays bounded."""
        if len(self.coins) < 4000:
            return
        stale = [mint for mint, coin in self.coins.items()
                 if not coin.entered and mint not in self.positions
                 and coin.last_trade_slot >= 0
                 and slot - coin.last_trade_slot > 6000]
        for mint in stale:
            del self.coins[mint]


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except ValueError:
            continue
        kind = message.get("type")
        if kind == "hello":
            bot = Bot(message)
        elif kind == "batch":
            if bot is None:
                bot = Bot({})
            orders = bot.on_batch(message)
            reply = {"type": "reply", "seq": _int(message.get("seq")),
                      "orders": orders}
            out.write(json.dumps(reply, separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            break


if __name__ == "__main__":
    main()
