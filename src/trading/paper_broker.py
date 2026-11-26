"""SQLite-backed paper-only broker; this module has no live order interfaces."""

from __future__ import annotations

import json
import sqlite3
import threading
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from src.trading.costs import CostModel


DEFAULT_DB = Path(__file__).resolve().parents[2] / "data" / "paper_trades.db"
_LOCK = threading.RLock()


class PaperBroker:
    """Persist virtual capital and trades for a single local educational account."""

    def __init__(
        self,
        database: Path = DEFAULT_DB,
        starting_capital: float = 100_000.0,
        costs: CostModel | None = None,
    ) -> None:
        if starting_capital <= 0:
            raise ValueError("Starting capital must be positive.")
        self.database = database
        self.starting_capital = starting_capital
        self.costs = costs or CostModel()
        self.database.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database, timeout=10)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with _LOCK, self._connect() as connection:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS paper_trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL CHECK(side IN ('long','short')),
                    quantity INTEGER NOT NULL CHECK(quantity > 0),
                    multiplier REAL NOT NULL CHECK(multiplier > 0),
                    entry_price REAL NOT NULL CHECK(entry_price > 0),
                    stop_price REAL NOT NULL CHECK(stop_price > 0),
                    target_price REAL NOT NULL CHECK(target_price > 0),
                    entry_cost REAL NOT NULL DEFAULT 0,
                    exit_price REAL,
                    exit_cost REAL,
                    gross_pnl REAL,
                    net_pnl REAL,
                    status TEXT NOT NULL CHECK(status IN ('open','closed')),
                    reason TEXT NOT NULL,
                    close_reason TEXT,
                    entry_at TEXT NOT NULL,
                    exit_at TEXT,
                    last_mark REAL,
                    last_mark_at TEXT
                )"""
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS paper_account (
                    id INTEGER PRIMARY KEY CHECK(id = 1),
                    starting_capital REAL NOT NULL
                )"""
            )
            connection.execute(
                "INSERT OR IGNORE INTO paper_account (id, starting_capital) VALUES (1, ?)",
                (self.starting_capital,),
            )

    def open_position(
        self,
        symbol: str,
        side: str,
        entry_price: float,
        stop_price: float,
        target_price: float,
        reason: str,
        risk_fraction: float = 0.01,
        multiplier: float = 1.0,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Size a virtual position by risk and persist one open trade."""
        if not symbol.strip() or side not in {"long", "short"}:
            raise ValueError("A symbol and long/short side are required.")
        if not all(math.isfinite(value) and value > 0 for value in (entry_price, stop_price, target_price, multiplier)):
            raise ValueError("Prices and multiplier must be positive.")
        if not math.isfinite(risk_fraction) or not 0 < risk_fraction <= 0.02:
            raise ValueError("Risk per paper position must be greater than zero and at most 2%.")
        if not reason.strip():
            raise ValueError("Record a reason in the paper journal.")
        if side == "long" and not stop_price < entry_price < target_price:
            raise ValueError("Long position requires stop < entry < target.")
        if side == "short" and not target_price < entry_price < stop_price:
            raise ValueError("Short position requires target < entry < stop.")
        now_text = (now or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat()
        with _LOCK, self._connect() as connection:
            account = float(connection.execute("SELECT starting_capital FROM paper_account WHERE id=1").fetchone()[0])
            rows = connection.execute(
                "SELECT COALESCE(SUM(entry_price * quantity * multiplier + entry_cost), 0) FROM paper_trades WHERE status='open'"
            ).fetchone()
            deployed = float(rows[0])
            available = max(0.0, account - deployed)
            unit_risk = abs(entry_price - stop_price) * multiplier
            risk_cash = account * risk_fraction
            quantity = min(
                int(risk_cash // unit_risk) if unit_risk else 0,
                int(available // (entry_price * multiplier)) if entry_price * multiplier else 0,
            )
            while quantity > 0:
                notional = entry_price * quantity * multiplier
                entry_cost = self.costs.estimate(notional, 1)
                if notional + entry_cost <= available:
                    break
                quantity -= 1
            if quantity < 1:
                raise ValueError("Virtual capital/risk budget is insufficient for even one unit after estimated costs.")
            cursor = connection.execute(
                """INSERT INTO paper_trades
                (symbol,side,quantity,multiplier,entry_price,stop_price,target_price,entry_cost,status,reason,entry_at,last_mark,last_mark_at)
                VALUES (?,?,?,?,?,?,?,?, 'open',?,?,?,?)""",
                (symbol.strip().upper(), side, quantity, multiplier, entry_price, stop_price, target_price,
                 entry_cost, reason.strip(), now_text, entry_price, now_text),
            )
            trade_id = int(cursor.lastrowid)
        return self.get_trade(trade_id)

    def close_position(
        self,
        trade_id: int,
        exit_price: float,
        reason: str = "manual paper close",
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Close a virtual trade and persist net P&L and journal reason."""
        if not math.isfinite(exit_price) or exit_price <= 0 or not reason.strip():
            raise ValueError("Exit price and close reason are required.")
        now_text = (now or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat()
        with _LOCK, self._connect() as connection:
            row = connection.execute("SELECT * FROM paper_trades WHERE id=? AND status='open'", (trade_id,)).fetchone()
            if row is None:
                raise ValueError("Open paper position was not found.")
            direction = 1 if row["side"] == "long" else -1
            gross = direction * (exit_price - row["entry_price"]) * row["quantity"] * row["multiplier"]
            exit_cost = self.costs.estimate(exit_price * row["quantity"] * row["multiplier"], 1)
            net = gross - float(row["entry_cost"]) - exit_cost
            connection.execute(
                """UPDATE paper_trades SET status='closed', exit_price=?, exit_cost=?, gross_pnl=?, net_pnl=?,
                close_reason=?, exit_at=?, last_mark=?, last_mark_at=? WHERE id=?""",
                (exit_price, exit_cost, gross, net, reason.strip(), now_text, exit_price, now_text, trade_id),
            )
        return self.get_trade(trade_id)

    def mark_positions(self, quotes: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
        """Update marks and trigger stop/target/time exits from supplied observed quotes."""
        with _LOCK, self._connect() as connection:
            rows = connection.execute("SELECT * FROM paper_trades WHERE status='open'").fetchall()
        results = []
        for row in rows:
            quote = quotes.get(row["symbol"])
            if not quote or not isinstance(quote.get("price"), (int, float)) or quote["price"] <= 0:
                continue
            price = float(quote["price"])
            stamp = quote.get("timestamp") or datetime.now(timezone.utc).isoformat()
            try:
                local_time = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
            except ValueError:
                local_time = datetime.now(timezone.utc)
            if local_time.tzinfo is None:
                local_time = local_time.replace(tzinfo=timezone.utc)
            side = row["side"]
            exit_reason = None
            if side == "long" and price <= row["stop_price"]:
                exit_reason = "stop_loss"
            elif side == "long" and price >= row["target_price"]:
                exit_reason = "target"
            elif side == "short" and price >= row["stop_price"]:
                exit_reason = "stop_loss"
            elif side == "short" and price <= row["target_price"]:
                exit_reason = "target"
            else:
                local_ist = local_time.astimezone(ZoneInfo("Asia/Kolkata"))
                if local_ist.hour > 15 or (local_ist.hour == 15 and local_ist.minute >= 15):
                    exit_reason = "3:15 PM IST time exit"
            if exit_reason:
                result = self.close_position(int(row["id"]), price, exit_reason, local_time)
            else:
                with _LOCK, self._connect() as connection:
                    connection.execute(
                        "UPDATE paper_trades SET last_mark=?, last_mark_at=? WHERE id=? AND status='open'",
                        (price, stamp, row["id"]),
                    )
                result = self.get_trade(int(row["id"]))
            results.append(result)
        return results

    def get_trade(self, trade_id: int) -> dict[str, Any]:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM paper_trades WHERE id=?", (trade_id,)).fetchone()
        if row is None:
            raise ValueError("Paper trade was not found.")
        return dict(row)

    def portfolio(self, marks: dict[str, float] | None = None) -> dict[str, Any]:
        """Return persisted positions, equity and realized/unrealized P&L."""
        marks = marks or {}
        with self._connect() as connection:
            starting = float(connection.execute("SELECT starting_capital FROM paper_account WHERE id=1").fetchone()[0])
            rows = [dict(row) for row in connection.execute("SELECT * FROM paper_trades ORDER BY id DESC")]
        open_rows, closed_rows = [], []
        unrealized = realized = 0.0
        for row in rows:
            if row["status"] == "open":
                mark = float(marks.get(row["symbol"], row["last_mark"] or row["entry_price"]))
                direction = 1 if row["side"] == "long" else -1
                pnl = direction * (mark - row["entry_price"]) * row["quantity"] * row["multiplier"] - row["entry_cost"]
                row["mark_price"] = mark
                row["unrealized_pnl"] = pnl
                unrealized += pnl
                open_rows.append(row)
            else:
                realized += float(row["net_pnl"] or 0)
                closed_rows.append(row)
        return {
            "mode": "paper_only",
            "starting_capital": starting,
            "realized_pnl": realized,
            "unrealized_pnl": unrealized,
            "equity": starting + realized + unrealized,
            "open_positions": open_rows,
            "closed_trades": closed_rows,
            "cost_assumptions": {
                "brokerage_per_order": self.costs.brokerage_per_order,
                "exchange_fee_rate": self.costs.exchange_fee_rate,
                "slippage_rate": self.costs.slippage_rate,
            },
            "warning": "Virtual portfolio only. No broker connection, real order, or financial advice.",
        }
