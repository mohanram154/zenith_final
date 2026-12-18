"""
Discrete-event OPD queue simulator comparing FCFS vs Triage-Priority queues.
Estimates emergency wait-time savings for hospital staffing and operations planning.
"""
import argparse
import heapq
from pathlib import Path
import sys
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from config import DATA_DIR, SUBMISSION_DIR


def _simulate(df: pd.DataFrame, n_doctors: int = 2, service_min: float = 10.0, use_priority: bool = True) -> pd.DataFrame:
    doc_free_at = [0.0 for _ in range(max(1, n_doctors))]
    heapq.heapify(doc_free_at)

    pending = []
    records = df.sort_values("arrival_min").reset_index(drop=True)
    i = 0
    n = len(records)
    waits = [0.0] * n

    def prio(lvl: str) -> int:
        s = str(lvl).strip().upper()
        if s in ("1", "2", "3", "4", "5"):
            return int(s)
        if s == "ABSTAIN":
            return 2
        return 3

    while i < n or pending:
        if not pending:
            next_arr = float(records.loc[i, "arrival_min"])
            current_t = max(doc_free_at[0], next_arr)
        else:
            current_t = doc_free_at[0]

        while i < n and float(records.loc[i, "arrival_min"]) <= current_t:
            arr = float(records.loc[i, "arrival_min"])
            pk = prio(records.loc[i, "triage_level"]) if use_priority else 0
            heapq.heappush(pending, (pk, arr, i))
            i += 1

        free_t = heapq.heappop(doc_free_at)
        _, arr_t, r_idx = heapq.heappop(pending)
        start_t = max(free_t, arr_t)
        waits[r_idx] = start_t - arr_t
        heapq.heappush(doc_free_at, start_t + service_min)

    out = records.copy()
    out["wait_min"] = waits
    return out


def run_simulation(arrivals_path: Path, preds_path: Path, n_doctors: int = 2, service_min: float = 10.0) -> None:
    arr = pd.read_csv(arrivals_path)
    pred = pd.read_csv(preds_path)
    df = arr.merge(pred[["visit_id", "triage_level"]], on="visit_id", how="inner")

    if "arrival_min" not in df.columns:
        time_col = next((c for c in ("arrival_time", "timestamp", "time") if c in df.columns), None)
        if time_col is None:
            df["arrival_min"] = [idx * 4.0 for idx in range(len(df))]
        else:
            dt = pd.to_datetime(df[time_col], errors="coerce")
            base = dt.min()
            df["arrival_min"] = ((dt - base).dt.total_seconds() / 60.0).fillna(0.0)

    fcfs = _simulate(df, n_doctors=n_doctors, service_min=service_min, use_priority=False)
    prio = _simulate(df, n_doctors=n_doctors, service_min=service_min, use_priority=True)

    emg_fcfs = fcfs["triage_level"].astype(str).isin(["1", "2"])
    emg_prio = prio["triage_level"].astype(str).isin(["1", "2"])

    avg_fcfs_all = fcfs["wait_min"].mean()
    avg_prio_all = prio["wait_min"].mean()
    avg_fcfs_emg = fcfs.loc[emg_fcfs, "wait_min"].mean() if emg_fcfs.any() else 0.0
    avg_prio_emg = prio.loc[emg_prio, "wait_min"].mean() if emg_prio.any() else 0.0

    print(f"=== OPD Queue Simulation ({len(df)} visits, {n_doctors} doctors, {service_min:.0f} min/visit) ===")
    print(f"All Visits   | FCFS: {avg_fcfs_all:.1f} min | Priority: {avg_prio_all:.1f} min")
    print(f"Emergencies  | FCFS: {avg_fcfs_emg:.1f} min | Priority: {avg_prio_emg:.1f} min | Saved: {avg_fcfs_emg - avg_prio_emg:.1f} min")


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate FCFS vs Triage-Priority OPD wait times.")
    parser.add_argument("--arrivals", type=Path, default=DATA_DIR / "arrival_log.csv")
    parser.add_argument("--preds", type=Path, default=SUBMISSION_DIR / "H1_predictions.csv")
    parser.add_argument("--doctors", type=int, default=2)
    parser.add_argument("--service-min", type=float, default=10.0)
    args = parser.parse_args()
    run_simulation(args.arrivals, args.preds, n_doctors=args.doctors, service_min=args.service_min)


if __name__ == "__main__":
    main()
