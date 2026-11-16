#!/usr/bin/env python3
"""Versioned per-entry HPC3 tariff ledger adapter. Preserves historical prices.

Never submits/cancels jobs or reads credentials.

Reserve BEFORE submitting a Slurm job, using its requested GPU count and walltime.
Bind the returned job ID exactly once. Settle only after reading the top-level
job's terminal State and ElapsedRaw from sacct (or equivalent scontrol evidence).
Do not settle .batch/.extern steps or sum their durations. Requeued allocations
need their full chargeable elapsed time, not just the latest attempt.

All writers must use this script and the SAME ledger path. Lock files are not
automatically broken, even if stale. The 50 CNY buffer cannot be spent by reserve.
This is an accounting guard, not a scheduler limit: the submitted job must have
the same GPUs and a walltime no greater than its reservation. External jobs are
tracked only; this script has no scheduler or network operations.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_CEILING
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
import uuid


RATE = Decimal("2.40")
PRICES = {"acd_u": Decimal("2.40"), "acd_ue": Decimal("3.75"), "emergency_acd": Decimal("6.00")}

def entry_rate(entry):
    partition = entry.get("partition", "acd_u")
    if partition not in PRICES:
        raise BudgetError("unknown per-entry HPC3 partition")
    rate = money(entry.get("rate_per_gpu_hour", "2.40"))
    if rate != PRICES[partition]:
        raise BudgetError("entry tariff does not match approved published partition price")
    return rate
MONEY_UNIT = Decimal("0.000001")
TERMINAL_STATES = {
    "COMPLETED", "CANCELLED", "FAILED", "TIMEOUT", "OUT_OF_MEMORY",
    "NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "DEADLINE", "REVOKED",
}
JOB_PATTERN = re.compile(r"[1-9][0-9]*(?:_[0-9]+)?\Z")


class BudgetError(Exception):
    """Invalid input, inconsistent ledger, or insufficient uncommitted budget."""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def integer(value, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not re.fullmatch(r"[0-9]+", str(value)):
        raise BudgetError(f"{name} must be an integer >= {minimum}")
    result = int(value)
    if result < minimum:
        raise BudgetError(f"{name} must be an integer >= {minimum}")
    return result


def money(value) -> Decimal:
    try:
        result = Decimal(str(value))
    except InvalidOperation as exc:
        raise BudgetError("invalid money value") from exc
    if not result.is_finite() or result < 0:
        raise BudgetError("money must be finite and nonnegative")
    return result


def cost(gpus: int, seconds: int, rate: Decimal = RATE) -> Decimal:
    return (rate * gpus * seconds / Decimal(3600)).quantize(
        MONEY_UNIT, rounding=ROUND_CEILING
    )


def amount(value: Decimal) -> str:
    return format(value, ".6f")


def job_id(value) -> str:
    result = str(value)
    if not JOB_PATTERN.fullmatch(result):
        raise BudgetError("job must be a positive Slurm job ID (optional array task); job steps are not accepted")
    return result


def validate(data: dict) -> None:
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise BudgetError("unsupported ledger schema")
    expected = {
        "rate_per_gpu_hour": "2.40", "total_limit": "600.00",
        "compute_limit": "550.00", "noncompute_buffer": "50.00",
    }
    for key, value in expected.items():
        if money(data.get(key)) != Decimal(value):
            raise BudgetError(f"{key} differs from approved policy ({value}); no automatic budget increases")
    if data.get("currency") != "CNY" or data.get("server") != "HPC3" or data.get("partition") != "acd_u":
        raise BudgetError("ledger must use HPC3 acd_u CNY pricing")
    if not isinstance(data.get("entries"), list) or not isinstance(data.get("audit"), list):
        raise BudgetError("entries and audit must be lists")
    authorization = [a for a in data['audit'] if a.get('event') == 'budget_policy_increase_20261116']
    if len(authorization) != 1 or authorization[0].get('user_message_id') != '01a1e448-5968-76c1-a838-e14a1095b10e':
        raise BudgetError('exact user budget authorization audit required')
    policy = authorization[0]
    if policy.get('old_limits') != {'total_limit':'500.00','compute_limit':'450.00','noncompute_buffer':'50.00'} or policy.get('new_limits') != expected:
        raise BudgetError('authorized limit transition differs')
    ids, labels, jobs = set(), set(), set()
    for entry in data["entries"]:
        rid, label = entry["reservation_id"], entry["label"]
        if not isinstance(rid, str) or not rid or rid in ids:
            raise BudgetError("missing/duplicate reservation ID")
        if not isinstance(label, str) or not label.strip() or label in labels:
            raise BudgetError("missing/duplicate reservation label")
        ids.add(rid)
        labels.add(label)
        gpus = integer(entry["gpus"], "gpus")
        seconds = integer(entry["max_seconds"], "max_seconds")
        if money(entry["reserved_cost"]) != cost(gpus, seconds, entry_rate(entry)):
            raise BudgetError(f"reservation cost mismatch: {rid}")
        if entry["state"] not in {"reserved", "bound", "settled"}:
            raise BudgetError(f"invalid reservation state: {rid}")
        if entry["state"] == "reserved":
            if entry.get("job_id") is not None:
                raise BudgetError("unbound reservation has job ID")
        else:
            jid = job_id(entry["job_id"])
            if jid in jobs:
                raise BudgetError(f"duplicate Slurm job: {jid}")
            jobs.add(jid)
        if entry["state"] == "settled":
            elapsed = integer(entry["elapsed_seconds"], "elapsed_seconds", minimum=0)
            if entry["slurm_status"] not in TERMINAL_STATES:
                raise BudgetError("settled job must have a terminal Slurm state")
            if entry.get("accounting_source") not in {"sacct", "scontrol"}:
                raise BudgetError("settled job needs an explicit Slurm accounting source")
            if money(entry["actual_cost"]) != cost(gpus, elapsed, entry_rate(entry)):
                raise BudgetError(f"actual cost mismatch: {rid}")


@contextmanager
def locked(path: Path, timeout: float = 5.0):
    lock_path = path.with_name(path.name + ".lock")
    deadline = time.monotonic() + timeout
    while True:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise BudgetError(f"ledger is locked: {lock_path}; inspect the owner before removing a stale lock")
            time.sleep(0.05)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump({"pid": os.getpid(), "created_at": now()}, handle)
            handle.flush()
            os.fsync(handle.fileno())
        yield
    finally:
        lock_path.unlink()


def save_atomic(path: Path, data: dict) -> None:
    validate(data)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def report(data: dict) -> dict:
    spent = sum((money(e["actual_cost"]) for e in data["entries"] if e["state"] == "settled"), Decimal(0))
    reserved = sum((money(e["reserved_cost"]) for e in data["entries"] if e["state"] != "settled"), Decimal(0))
    available = money(data["compute_limit"]) - spent - reserved
    return {
        "currency": "CNY", "rate_per_gpu_hour": amount(RATE),
        "per_entry_tariffs": True, "partition_rates": {k: amount(v) for k,v in PRICES.items()},
        "total_limit": data["total_limit"], "compute_limit": data["compute_limit"],
        "noncompute_buffer": data["noncompute_buffer"],
        "settled_compute_cost": amount(spent), "pending_reserved_cost": amount(reserved),
        "available_compute_budget": amount(available),
        "committed_total_including_buffer": amount(spent + reserved + money(data["noncompute_buffer"])),
        "budget_exceeded": available < 0,
        "entries": data["entries"],
    }


def apply(data: dict, args) -> tuple[dict, bool]:
    if args.command == "report":
        return report(data), False
    if args.command == "reserve":
        label = args.label.strip()
        if not label or len(label) > 200 or any(ord(char) < 32 for char in label):
            raise BudgetError("label must contain 1-200 printable characters")
        if any(e["label"] == label for e in data["entries"]):
            raise BudgetError("label already exists; inspect report and reuse its reservation, do not submit a duplicate job")
        gpus = integer(args.gpus, "gpus")
        minutes = integer(args.minutes, "minutes")
        partition = getattr(args, "partition", "acd_u")
        if partition not in PRICES: raise BudgetError("unknown partition")
        rate = PRICES[partition]
        estimate = cost(gpus, minutes * 60, rate)
        available = Decimal(report(data)["available_compute_budget"])
        if estimate > available:
            raise BudgetError(f"reservation rejected: {amount(estimate)} CNY requested, {amount(available)} CNY available; notify the user before changing the approved budget")
        entry = {
            "reservation_id": "r-" + uuid.uuid4().hex,
            "label": label, "external": False, "gpus": gpus,
            "max_seconds": minutes * 60, "reserved_cost": amount(estimate),
            "partition": partition, "rate_per_gpu_hour": amount(rate),
            "state": "reserved", "job_id": None, "created_at": now(),
        }
        data["entries"].append(entry)
    elif args.command == "bind":
        matches = [e for e in data["entries"] if e["reservation_id"] == args.reservation]
        if not matches:
            raise BudgetError("unknown reservation ID")
        entry = matches[0]
        jid = job_id(args.job)
        if entry.get("job_id") == jid:
            return {"entry": entry, "idempotent": True, "budget": report(data)}, False
        if entry["state"] != "reserved":
            raise BudgetError("reservation is already bound/settled; cannot replace its job ID")
        if any(e.get("job_id") == jid for e in data["entries"]):
            raise BudgetError("Slurm job is already bound to another reservation")
        entry.update(state="bound", job_id=jid, bound_at=now())
    else:
        jid = job_id(args.job)
        matches = [e for e in data["entries"] if e.get("job_id") == jid]
        if not matches:
            raise BudgetError("job is not explicitly recorded in this ledger")
        entry = matches[0]
        elapsed = integer(args.elapsed_seconds, "elapsed_seconds", minimum=0)
        status = args.status.upper()
        if status not in TERMINAL_STATES:
            raise BudgetError("settle requires a terminal Slurm state; pending/running allocations keep their full reservation")
        if entry["state"] == "settled":
            if entry["elapsed_seconds"] != elapsed or entry["slurm_status"] != status:
                raise BudgetError("job already settled with different data; inspect accounting before correcting the ledger")
            return {"entry": entry, "idempotent": True, "budget": report(data)}, False
        entry.update(
            state="settled", elapsed_seconds=elapsed, slurm_status=status,
            accounting_source=args.source, actual_cost=amount(cost(entry["gpus"], elapsed, entry_rate(entry))),
            settled_at=now(), exceeded_reserved_walltime=elapsed > entry["max_seconds"],
        )
    data["audit"].append({"action": args.command, "reservation_id": entry["reservation_id"], "at": now(), "job_id": entry.get("job_id")})
    return {"entry": entry, "budget": report(data)}, True


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    result.add_argument("--ledger", type=Path, default=Path(__file__).with_name("budget.json"))
    commands = result.add_subparsers(dest="command", required=True)
    reserve = commands.add_parser("reserve", help="reserve maximum compute cost before job submission")
    reserve.add_argument("--label", required=True)
    reserve.add_argument("--partition", choices=list(PRICES), default="acd_u")
    reserve.add_argument("--gpus", required=True)
    reserve.add_argument("--minutes", required=True, help="maximum submitted Slurm walltime in whole minutes")
    bind = commands.add_parser("bind", help="attach exactly one submitted Slurm job ID")
    bind.add_argument("--reservation", required=True)
    bind.add_argument("--job", required=True)
    settle = commands.add_parser("settle", help="record terminal top-level Slurm accounting")
    settle.add_argument("--job", required=True)
    settle.add_argument("--elapsed-seconds", required=True, help="actual chargeable allocation seconds, normally sacct ElapsedRaw")
    settle.add_argument("--status", required=True, help="terminal top-level Slurm State")
    settle.add_argument("--source", required=True, choices=["sacct", "scontrol"])
    commands.add_parser("report", help="show settled cost, all pending reservations, and remaining compute budget")
    return result


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    path = args.ledger.resolve()
    try:
        with locked(path):
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            validate(data)
            output, changed = apply(data, args)
            if changed:
                save_atomic(path, data)
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0
    except (BudgetError, OSError, ValueError, KeyError, TypeError, ArithmeticError) as exc:
        print(f"budget_guard: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
