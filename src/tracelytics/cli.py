"""CLI: tracelytics submit / jobs list|status|resume|retry-failed|cancel / recover"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

from .analyzer import NetworkTraceAnalyzer
from .checkpoint import STAGES
from .config import default_config, load_config
from .errors import SimulatedCrash


def _analyzer(args) -> NetworkTraceAnalyzer:
    parser_name = getattr(args, "parser", None) or getattr(args, "submit_parser", None)
    if getattr(args, "config", None):
        return NetworkTraceAnalyzer.from_config(args.config, data_dir=getattr(args, "data_dir", None),
                                                parser=parser_name)
    cfg = default_config()
    return NetworkTraceAnalyzer(cfg, data_dir=getattr(args, "data_dir", None) or "./data",
                                parser=parser_name)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tracelytics")
    parser.add_argument("--config", default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--parser", default=None,
                        help="parser adapter: auto, generic-transaction, or any registered name")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_submit = sub.add_parser("submit")
    p_submit.add_argument("file")
    p_submit.add_argument("--parser", dest="submit_parser", default=None,
                          help="parser adapter: auto, generic-transaction, or any registered name")
    sub.add_parser("recover")

    p_jobs = sub.add_parser("jobs")
    jobs_sub = p_jobs.add_subparsers(dest="jobs_cmd", required=True)
    jobs_sub.add_parser("list")
    for name in ("status", "resume", "retry-failed", "cancel"):
        sp = jobs_sub.add_parser(name)
        sp.add_argument("job_id")

    args = parser.parse_args(argv)
    analyzer = _analyzer(args)
    submission_started_at = None
    submission_started_clock = None
    progress_line = False
    try:
        if args.cmd == "submit":
            submission_started_at = datetime.now().astimezone()
            submission_started_clock = time.monotonic()
            last_percent = [-1]
            print(f"Started at: {submission_started_at.strftime('%Y-%m-%d %H:%M:%S %Z')}")

            def show_progress(stage: str, completed: int, total: int, records: int) -> None:
                nonlocal progress_line
                stage_index = STAGES.index(stage)
                stage_fraction = min(1.0, completed / max(1, total))
                percent = int((stage_index + stage_fraction) * 100 / len(STAGES))
                if percent == last_percent[0]:
                    return
                last_percent[0] = percent
                elapsed = time.monotonic() - submission_started_clock
                width = 28
                filled = int(width * percent / 100)
                bar = "=" * filled + (">" if filled < width else "") + " " * max(0, width - filled - 1)
                print(f"\r[{bar}] {percent:3d}% {stage} records={records} elapsed={elapsed:.1f}s",
                      end="", flush=True)
                progress_line = True

            job = analyzer.submit(args.file, progress_callback=show_progress)
            if progress_line:
                print()
            elapsed = time.monotonic() - submission_started_clock
            print(f"job {job.id} state={job.state} packets={job.last_committed_packet_number} "
                  f"started_at={submission_started_at.isoformat(timespec='seconds')} elapsed={elapsed:.2f}s")
            return 0
        if args.cmd == "recover":
            results = analyzer.recover_interrupted_jobs()
            print(f"recovered {len(results)} interrupted job(s)")
            for r in results:
                print(f"  {r['job_id']}: corrupt_batches={r['corrupt_batches']} recovered_llm_tasks={r['recovered_llm_tasks']}")
            return 0
        if args.cmd == "jobs":
            if args.jobs_cmd == "list":
                for j in analyzer.list_jobs():
                    print(f"{j.id}  {j.state}  {j.input_path}  packets={j.last_committed_packet_number} stage={j.current_stage}")
                return 0
            if args.jobs_cmd == "status":
                j = analyzer.status(args.job_id)
                if not j:
                    print(f"unknown job {args.job_id}", file=sys.stderr); return 2
                print(f"id: {j.id}\nstate: {j.state}\nstage: {j.current_stage}\ninput: {j.input_path}\n"
                      f"fingerprint: {j.fingerprint}\nsize: {j.file_size}\npackets: {j.last_committed_packet_number}\n"
                      f"byte_offset: {j.last_committed_byte_offset}\nlast_batch: {j.last_committed_batch_id}\n"
                      f"completed: {j.completed_segments}\nerror: {j.error}")
                return 0
            if args.jobs_cmd == "resume":
                result = analyzer.resume(args.job_id)
                print(f"resumed {args.job_id}: {result}")
                return 0
            if args.jobs_cmd == "retry-failed":
                result = analyzer.retry_failed(args.job_id)
                print(f"retried {args.job_id}: {result}")
                return 0
            if args.jobs_cmd == "cancel":
                analyzer.cancel(args.job_id)
                print(f"cancelled {args.job_id}")
                return 0
    except SimulatedCrash as e:
        if progress_line:
            print()
        print(f"interrupted (simulated crash): {e} - progress is checkpointed, run 'jobs resume' to continue", file=sys.stderr)
        if submission_started_clock is not None:
            print(f"started_at={submission_started_at.isoformat(timespec='seconds')} "
                  f"elapsed={time.monotonic() - submission_started_clock:.2f}s", file=sys.stderr)
        return 3
    except Exception as e:  # noqa: BLE001
        if progress_line:
            print()
        if submission_started_clock is not None:
            print(f"started_at={submission_started_at.isoformat(timespec='seconds')} "
                  f"elapsed={time.monotonic() - submission_started_clock:.2f}s", file=sys.stderr)
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
