"""Option-chain snapshot persistence and replay; never bypass provider controls."""

from __future__ import annotations

import json
import os
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


OPTIONS_DIR = Path(__file__).resolve().parents[2] / "data" / "options"
_LOCK = threading.RLock()
_SYMBOL = re.compile(r"^[A-Za-z0-9^=.-]{1,32}$")


def _safe_symbol(symbol: str) -> str:
    if not _SYMBOL.fullmatch(symbol):
        raise ValueError("Invalid option snapshot symbol.")
    return symbol.replace("^", "_")


def save_snapshot(
    symbol: str,
    chain: dict[str, Any],
    directory: Path = OPTIONS_DIR,
) -> Path | None:
    """Persist only successful provider responses as timestamped JSON snapshots."""
    if (
        chain.get("status") != "available"
        or chain.get("symbol") != symbol
        or not chain.get("expiry")
        or not chain.get("as_of")
    ):
        return None
    symbol_safe = _safe_symbol(symbol)
    directory.mkdir(parents=True, exist_ok=True)
    snapshot_at = str(chain.get("as_of") or datetime.now(timezone.utc).isoformat())
    timestamp = datetime.fromisoformat(snapshot_at.replace("Z", "+00:00")).astimezone(timezone.utc)
    filename = f"{symbol_safe}_{timestamp.strftime('%Y%m%dT%H%M%SZ')}_{chain['expiry']}.json"
    path = directory / filename
    payload = dict(chain)
    payload["snapshot_saved_at"] = datetime.now(timezone.utc).isoformat()
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    with _LOCK:
        temporary.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
        temporary.replace(path)
    return path


def list_snapshots(symbol: str, directory: Path = OPTIONS_DIR) -> list[dict[str, str]]:
    """List saved snapshots newest first without loading their chain payloads."""
    safe = _safe_symbol(symbol)
    if not directory.exists():
        return []
    items = []
    for path in directory.glob(f"{safe}_*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            items.append({
                "file": path.name,
                "symbol": str(data.get("symbol", symbol)),
                "expiry": str(data.get("expiry", "")),
                "as_of": str(data.get("as_of", "")),
                "status": str(data.get("status", "unknown")),
            })
        except (OSError, ValueError, TypeError):
            continue
    return sorted(items, key=lambda item: item["as_of"], reverse=True)


def load_snapshot(
    symbol: str,
    filename: str | None = None,
    directory: Path = OPTIONS_DIR,
) -> dict[str, Any] | None:
    """Load an actual saved response and mark it as a stale replay, never live."""
    safe = _safe_symbol(symbol)
    available = {item["file"] for item in list_snapshots(symbol, directory)}
    if not available:
        return None
    selected = filename or next(iter(available))
    if selected not in available or Path(selected).name != selected:
        raise ValueError("Snapshot filename does not belong to this ticker.")
    path = directory / selected
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Unable to read option snapshot {selected}: {exc}") from exc
    if result.get("symbol") != symbol or result.get("status") != "available":
        raise ValueError("Snapshot does not contain an available chain for the requested ticker.")
    result["status"] = "replay"
    result["data_status"] = "stale_replay"
    result["cache_status"] = "disk_replay"
    result["quote_freshness"] = (
        f"Historical replay from {result.get('as_of', 'unknown time')}; not live and not suitable as a current quote."
    )
    return result
