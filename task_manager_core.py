# -*- coding: utf-8 -*-
"""Core task management engine for the DMS All-in-One pipeline.

Manages concurrent execution of main_workflow.py tasks with:
- Configurable concurrency limits
- CPU/memory-aware scheduling via psutil
- Per-task progress tracking via progress.json files
- Console output capture to log files
- Graceful termination handling (SIGTERM / core dump detection)
"""

__version__ = "0.20.1"

import os
import sys
import csv
import shutil
import time
import signal
import logging
import subprocess
import threading
from enum import Enum
from dataclasses import dataclass, asdict
from typing import List, Optional, Callable
from pathlib import Path

import yaml

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

logger = logging.getLogger(__name__)

# Marker printed by main_workflow.py for output directory detection
OUTPUT_DIR_MARKER = "##TASK_OUTPUT_DIR:"


class TaskStatus(Enum):
    """Status of a task in the queue."""
    QUEUED = "Queued"
    RUNNING = "Running"
    COMPLETED = "Completed"
    FAILED = "Failed"
    STOPPED = "Stopped"
    SKIPPED = "Skipped"
    IMPORTED = "Imported"


@dataclass
class TaskDefinition:
    """Definition of a single pipeline task."""
    task_name: str
    config_path: str
    base_output_dir: str
    r1_file_path: str
    r2_file_path: str
    input_mode_override: str = ""  # per-task input_mode override (empty = follow yaml)


@dataclass
class TaskState:
    """Mutable runtime state of a task."""
    status: TaskStatus = TaskStatus.QUEUED
    progress_current: int = 0
    progress_total: int = 0
    batch_num: int = 0
    output_dir: str = ""
    pid: int = 0
    exit_code: Optional[int] = None
    error_message: str = ""
    start_time: float = 0.0
    end_time: float = 0.0
    log_file_path: str = ""


def _sanitize_filename(name: str) -> str:
    """Sanitize a string for use in a filename."""
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)


class TaskRunner:
    """Manages a single main_workflow.py subprocess."""

    def __init__(self, task_def: TaskDefinition,
                 python_executable: str = sys.executable,
                 working_dir: str = ".",
                 extra_args: Optional[List[str]] = None):
        self.task_def = task_def
        self.state = TaskState()
        self._process: Optional[subprocess.Popen] = None
        self._reader_thread: Optional[threading.Thread] = None
        self._output_lines: list = []
        self._output_lock = threading.Lock()
        self._log_file_handle = None
        self._python_exec = python_executable
        self._working_dir = working_dir
        self._extra_args = extra_args or []
        self._stop_requested = False
        # Progress snapshots for speed calculation: list of (timestamp, progress_current)
        self._progress_snapshots: List[tuple] = []
        self._last_snapshot_batch: int = -1
        self._memory_mb: float = 0.0  # last measured RSS in MB

    def start(self):
        """Start the task subprocess."""
        if self.state.status == TaskStatus.RUNNING:
            return

        self.state.status = TaskStatus.RUNNING
        self.state.start_time = time.time()
        self.state.end_time = 0.0
        self.state.exit_code = None
        self.state.error_message = ""
        self.state.progress_current = 0
        self.state.progress_total = 0
        self._stop_requested = False

        # Create base_output_dir if needed
        os.makedirs(self.task_def.base_output_dir, exist_ok=True)

        # Set up log file
        log_name = f"task_manager_{_sanitize_filename(self.task_def.task_name)}.log"
        self.state.log_file_path = os.path.join(self.task_def.base_output_dir, log_name)
        self._log_file_handle = open(self.state.log_file_path, 'w', buffering=1)

        # Build command — determine input_mode to pass R1/R2 under the correct argument.
        # Priority: task_def.input_mode_override > extra_args --input_mode > YAML > 'fastq'.
        _input_mode = None
        if self.task_def.input_mode_override:
            _input_mode = self.task_def.input_mode_override
        if _input_mode is None:
            for _ea_i, _ea_v in enumerate(self._extra_args):
                if _ea_v == '--input_mode' and _ea_i + 1 < len(self._extra_args):
                    _input_mode = self._extra_args[_ea_i + 1]
                    break
        if _input_mode is None:
            try:
                with open(self.task_def.config_path, 'r') as _cfg_f:
                    _cfg = yaml.safe_load(_cfg_f)
                    if isinstance(_cfg, dict):
                        _input_mode = _cfg.get('input_mode', 'fastq')
            except Exception as _cfg_err:
                logger.warning(
                    f"Could not read input_mode from {self.task_def.config_path}: {_cfg_err}. "
                    f"Defaulting to 'fastq'.")
        if _input_mode is None:
            _input_mode = 'fastq'

        # Choose the correct workflow script based on input_mode
        _block_modes = ('fastq_file_block', 'fastq_list_block')
        _allgpu_modes = ('fastq_pair_allgpu', 'fastq_pair_list_allgpu')
        if _input_mode in _block_modes:
            _workflow_script = "main_workflow_blocks.py"
        elif _input_mode in _allgpu_modes:
            _workflow_script = "main_workflow_allgpu.py"
        else:
            _workflow_script = "main_workflow.py"

        cmd = [
            self._python_exec, _workflow_script,
            "--config", self.task_def.config_path,
            "--base_output_dir", self.task_def.base_output_dir,
        ]
        if _input_mode in ('fastq_paired_list', 'fastq_list_block', 'fastq_pair_list_allgpu'):
            cmd.extend(["--r1_list_path", self.task_def.r1_file_path,
                        "--r2_list_path", self.task_def.r2_file_path])
        else:
            if self.task_def.r1_file_path:
                cmd.extend(["--r1_file_path", self.task_def.r1_file_path])
            if self.task_def.r2_file_path:
                cmd.extend(["--r2_file_path", self.task_def.r2_file_path])
        # Inject per-task input_mode override so the workflow script sees it
        if self.task_def.input_mode_override:
            cmd.extend(["--input_mode", self.task_def.input_mode_override])
        cmd.extend(self._extra_args)

        self._log_file_handle.write(f"[Task Manager] Starting task: {self.task_def.task_name}\n")
        self._log_file_handle.write(f"[Task Manager] Command: {' '.join(cmd)}\n")
        self._log_file_handle.write(f"[Task Manager] Working dir: {os.path.abspath(self._working_dir)}\n")
        self._log_file_handle.write(f"[Task Manager] Time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        self._log_file_handle.write("=" * 80 + "\n")
        self._log_file_handle.flush()

        try:
            popen_kwargs = dict(
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                cwd=self._working_dir,
                bufsize=1,
                universal_newlines=True,
            )
            # On Unix, create a new process group for clean termination
            if sys.platform != 'win32':
                popen_kwargs['preexec_fn'] = os.setsid

            self._process = subprocess.Popen(cmd, **popen_kwargs)
            self.state.pid = self._process.pid
        except Exception as e:
            self.state.status = TaskStatus.FAILED
            self.state.error_message = f"Failed to start process: {e}"
            self.state.end_time = time.time()
            self._log_file_handle.write(f"[Task Manager] ERROR: {self.state.error_message}\n")
            self._log_file_handle.close()
            return

        # Start reader thread to capture output
        self._reader_thread = threading.Thread(target=self._read_output, daemon=True)
        self._reader_thread.start()

    def _read_output(self):
        """Read subprocess output in a background thread."""
        try:
            for line in self._process.stdout:
                # Write to log file
                if self._log_file_handle and not self._log_file_handle.closed:
                    self._log_file_handle.write(line)
                    self._log_file_handle.flush()

                # Parse for output directory marker
                stripped = line.strip()
                if stripped.startswith(OUTPUT_DIR_MARKER):
                    dir_path = stripped[len(OUTPUT_DIR_MARKER):]
                    self.state.output_dir = dir_path.strip()

                # Store in ring buffer (keep last ~3000 lines)
                with self._output_lock:
                    self._output_lines.append(line)
                    if len(self._output_lines) > 5000:
                        self._output_lines = self._output_lines[-3000:]
        except (ValueError, OSError):
            pass  # Pipe closed
        finally:
            if self._log_file_handle and not self._log_file_handle.closed:
                self._log_file_handle.write("\n[Task Manager] Output stream ended.\n")
                self._log_file_handle.close()

    def poll(self):
        """Check subprocess status and update progress from progress.json."""
        if self._process is None:
            return

        # Update progress from progress.yaml
        if self.state.output_dir:
            progress_file = os.path.join(self.state.output_dir, "progress.yaml")
            try:
                with open(progress_file, 'r') as f:
                    data = yaml.safe_load(f)
                if data:
                    self.state.progress_current = data.get("current", 0)
                    self.state.progress_total = data.get("total", 0)
                    new_batch = data.get("batch_num", 0)
                    if new_batch != self._last_snapshot_batch and new_batch > 0:
                        self._last_snapshot_batch = new_batch
                        self._progress_snapshots.append(
                            (time.time(), self.state.progress_current))
                    self.state.batch_num = new_batch
            except (FileNotFoundError, yaml.YAMLError, OSError):
                pass

        ret = self._process.poll()
        if ret is not None:
            # Process has finished
            self.state.exit_code = ret
            self.state.end_time = time.time()

            if self._stop_requested:
                self.state.status = TaskStatus.STOPPED
                self.state.error_message = "Stopped by user"
            elif ret == 0:
                # Check for sentinel file (different workflow scripts use different names)
                if self.state.output_dir:
                    _sentinel_names = ("program exit normally", "COMPLETED")
                    sentinel_found = any(
                        os.path.exists(os.path.join(self.state.output_dir, sn))
                        for sn in _sentinel_names
                    )
                    if sentinel_found:
                        self.state.status = TaskStatus.COMPLETED
                        # Read final progress from progress.yaml (actual values, not forced 100%)
                        final_progress = os.path.join(self.state.output_dir, "progress.yaml")
                        try:
                            with open(final_progress, 'r') as fp:
                                pdata = yaml.safe_load(fp)
                            if pdata:
                                self.state.progress_current = pdata.get("current", self.state.progress_current)
                                self.state.progress_total = pdata.get("total", self.state.progress_total)
                        except (FileNotFoundError, yaml.YAMLError, OSError):
                            pass
                    else:
                        self.state.status = TaskStatus.FAILED
                        self.state.error_message = "Exited 0 but sentinel file missing"
                else:
                    # No output dir detected, but exit 0 — assume success
                    self.state.status = TaskStatus.COMPLETED
            elif ret < 0 and sys.platform != 'win32':
                # Killed by signal (Unix)
                sig_num = -ret
                sig_name = f"signal {sig_num}"
                try:
                    sig_name = signal.Signals(sig_num).name
                except (ValueError, AttributeError):
                    pass

                if sig_num == signal.SIGSEGV:
                    self.state.error_message = f"Core dump (Segmentation fault, {sig_name})"
                elif sig_num == signal.SIGABRT:
                    self.state.error_message = f"Aborted ({sig_name})"
                elif sig_num == signal.SIGTERM:
                    self.state.error_message = f"Terminated ({sig_name})"
                else:
                    self.state.error_message = f"Killed by {sig_name}"
                self.state.status = TaskStatus.FAILED if not self._stop_requested else TaskStatus.STOPPED
            else:
                self.state.status = TaskStatus.FAILED
                self.state.error_message = f"Process exited with code {ret}"

            # Enrich error_message with last stderr/traceback lines when failed
            if self.state.status == TaskStatus.FAILED:
                self._enrich_error_from_output()

            # Wait for reader thread to finish
            if self._reader_thread and self._reader_thread.is_alive():
                self._reader_thread.join(timeout=5)

            # Copy console log into the run output directory
            self._move_log_to_output_dir()

    def _enrich_error_from_output(self):
        """Extract the last error/traceback from output to enrich error_message."""
        with self._output_lock:
            tail = self._output_lines[-50:]
        if not tail:
            return
        # Look for the last ERROR line or traceback
        error_lines = []
        in_traceback = False
        for line in tail:
            stripped = line.strip()
            if stripped.startswith("Traceback (most recent call last)"):
                in_traceback = True
                error_lines = [stripped]
            elif in_traceback:
                error_lines.append(stripped)
                # End of traceback: a line that doesn't start with whitespace/File
                if (stripped and not stripped.startswith("File ")
                        and not stripped.startswith("raise ")
                        and not line.startswith(" ") and not line.startswith("\t")
                        and "Error" in stripped):
                    in_traceback = False
            elif "ERROR" in stripped or "Error:" in stripped:
                error_lines = [stripped]
        if error_lines:
            # Take the last meaningful error line(s), keep it concise
            summary = error_lines[-1] if error_lines else ""
            if len(summary) > 300:
                summary = summary[:300] + "..."
            base = self.state.error_message
            if summary and summary not in base:
                self.state.error_message = f"{base} | {summary}" if base else summary

    def _move_log_to_output_dir(self):
        """Move the console log file into the run output directory.
        
        The log starts in base_output_dir (because the run dir doesn't exist
        yet at start time), then is moved into the run dir after completion.
        """
        if (not self.state.output_dir or not self.state.log_file_path
                or not os.path.isfile(self.state.log_file_path)
                or not os.path.isdir(self.state.output_dir)):
            return
        try:
            dest = os.path.join(self.state.output_dir,
                                os.path.basename(self.state.log_file_path))
            shutil.move(self.state.log_file_path, dest)
            self.state.log_file_path = dest
        except Exception:
            pass

    def stop(self):
        """Stop the subprocess gracefully (SIGTERM, then SIGKILL after timeout)."""
        if self._process is None or self._process.poll() is not None:
            return

        self._stop_requested = True

        try:
            if sys.platform == 'win32':
                self._process.terminate()
            else:
                # Send SIGTERM to the entire process group
                os.killpg(os.getpgid(self._process.pid), signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            pass

        # Wait briefly, then force kill if still alive
        try:
            self._process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                if sys.platform == 'win32':
                    self._process.kill()
                else:
                    os.killpg(os.getpgid(self._process.pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                pass

    def get_output_tail(self, n_lines: int = 500) -> str:
        """Get the last N lines of captured console output."""
        with self._output_lock:
            lines = self._output_lines[-n_lines:]
        return "".join(lines)

    def get_elapsed_time(self) -> float:
        """Get elapsed time in seconds."""
        if self.state.start_time == 0:
            return 0.0
        end = self.state.end_time if self.state.end_time > 0 else time.time()
        return end - self.state.start_time

    def get_elapsed_str(self) -> str:
        """Get elapsed time as a formatted string."""
        secs = self.get_elapsed_time()
        if secs == 0:
            return ""
        m, s = divmod(int(secs), 60)
        h, m = divmod(m, 60)
        if h > 0:
            return f"{h}h {m:02d}m {s:02d}s"
        return f"{m}m {s:02d}s"

    def get_recent_speed(self, n_batches: int = 5) -> float:
        """Compute items/sec from the last n batch snapshots. Returns 0 if insufficient data."""
        snaps = self._progress_snapshots
        if len(snaps) < 2:
            return 0.0
        # Use at most the last n+1 snapshots to cover n batch intervals
        window = snaps[-(n_batches + 1):]
        dt = window[-1][0] - window[0][0]
        dp = window[-1][1] - window[0][1]
        if dt <= 0 or dp <= 0:
            return 0.0
        return dp / dt

    def get_memory_mb(self) -> float:
        """Return the current RSS memory usage of the subprocess in MB.
        Returns 0 if not running or psutil unavailable."""
        if not HAS_PSUTIL or self._process is None or self._process.poll() is not None:
            self._memory_mb = 0.0
            return 0.0
        try:
            proc = psutil.Process(self._process.pid)
            # Include child processes (e.g. numba workers)
            mem = proc.memory_info().rss
            for child in proc.children(recursive=True):
                try:
                    mem += child.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            self._memory_mb = mem / (1024 * 1024)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            self._memory_mb = 0.0
        return self._memory_mb


class TaskQueue:
    """Manages concurrent execution of multiple pipeline tasks.

    The scheduler runs in a background thread.  It periodically polls
    running tasks, starts new ones when resources allow, and invokes
    optional callbacks on state transitions so the GUI can react.
    """

    def __init__(self, max_concurrent: int = 2,
                 memory_limit_mb: int = 3000,
                 python_executable: str = sys.executable,
                 working_dir: str = ".",
                 extra_args: Optional[List[str]] = None):
        self.max_concurrent = max_concurrent
        self.memory_limit_mb = memory_limit_mb
        self._python_exec = python_executable
        self._working_dir = working_dir
        self._extra_args = extra_args or []

        self.runners: List[TaskRunner] = []
        self._queue_active = False
        self._paused = False
        self._scheduler_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        # Callbacks (set by GUI)
        self.on_task_status_changed: Optional[Callable[[int, TaskStatus], None]] = None
        self.on_task_progress_changed: Optional[Callable[[int], None]] = None
        self.on_queue_finished: Optional[Callable[[], None]] = None

    # ── Task management ──────────────────────────────────────────────

    def add_task(self, task_def: TaskDefinition) -> int:
        """Add a task to the queue. Returns the task index."""
        runner = TaskRunner(
            task_def,
            python_executable=self._python_exec,
            working_dir=self._working_dir,
            extra_args=self._extra_args,
        )
        self.runners.append(runner)
        return len(self.runners) - 1

    def remove_task(self, index: int) -> bool:
        """Remove a queued or skipped (not running) task. Returns True on success."""
        if 0 <= index < len(self.runners):
            if self.runners[index].state.status in (TaskStatus.QUEUED, TaskStatus.SKIPPED):
                self.runners.pop(index)
                return True
        return False

    def reset_task(self, index: int) -> bool:
        """Reset a completed/failed/stopped/skipped task back to queued. Returns True on success."""
        if 0 <= index < len(self.runners):
            status = self.runners[index].state.status
            if status in (TaskStatus.COMPLETED, TaskStatus.FAILED,
                          TaskStatus.STOPPED, TaskStatus.SKIPPED):
                td = self.runners[index].task_def
                self.runners[index] = TaskRunner(
                    td,
                    python_executable=self._python_exec,
                    working_dir=self._working_dir,
                    extra_args=self._extra_args,
                )
                return True
        return False

    def skip_task(self, index: int) -> bool:
        """Mark a queued task as skipped. Returns True on success."""
        if 0 <= index < len(self.runners):
            if self.runners[index].state.status == TaskStatus.QUEUED:
                self.runners[index].state.status = TaskStatus.SKIPPED
                return True
        return False

    # ── Queue control ────────────────────────────────────────────────

    def start_queue(self):
        """Start processing the task queue in a background thread."""
        if self._queue_active:
            return
        self._queue_active = True
        self._stop_event.clear()
        self._scheduler_thread = threading.Thread(target=self._scheduler_loop, daemon=True)
        self._scheduler_thread.start()

    def pause_queue(self):
        """Pause the queue: no new tasks will start, but running ones continue."""
        self._paused = True

    def resume_queue(self):
        """Resume a paused queue: allow new tasks to start again."""
        self._paused = False

    @property
    def is_paused(self) -> bool:
        return self._paused

    def stop_all(self):
        """Stop all running tasks and the queue."""
        self._stop_event.set()
        self._queue_active = False
        self._paused = False

        for runner in self.runners:
            if runner.state.status == TaskStatus.RUNNING:
                runner.stop()

        if self._scheduler_thread and self._scheduler_thread.is_alive():
            self._scheduler_thread.join(timeout=15)

        # Final poll so each runner detects process exit and transitions
        # to STOPPED (or FAILED).  If the process is somehow still alive
        # after the SIGKILL timeout, force the status to STOPPED.
        for runner in self.runners:
            if runner.state.status == TaskStatus.RUNNING:
                runner.poll()
            if runner.state.status == TaskStatus.RUNNING:
                runner.state.status = TaskStatus.STOPPED
                runner.state.end_time = time.time()

    def stop_task(self, index: int):
        """Stop a specific running task."""
        if 0 <= index < len(self.runners):
            runner = self.runners[index]
            if runner.state.status == TaskStatus.RUNNING:
                runner.stop()

    # ── Queries ──────────────────────────────────────────────────────

    @property
    def is_active(self) -> bool:
        return self._queue_active

    def is_finished(self) -> bool:
        """True when no tasks are queued or running."""
        if self._queue_active:
            return False
        return all(
            r.state.status in (TaskStatus.COMPLETED, TaskStatus.FAILED,
                               TaskStatus.STOPPED, TaskStatus.SKIPPED,
                               TaskStatus.IMPORTED)
            for r in self.runners
        )

    def running_count(self) -> int:
        return sum(1 for r in self.runners if r.state.status == TaskStatus.RUNNING)

    def completed_count(self) -> int:
        return sum(1 for r in self.runners if r.state.status == TaskStatus.COMPLETED)

    def failed_count(self) -> int:
        return sum(1 for r in self.runners
                   if r.state.status in (TaskStatus.FAILED, TaskStatus.STOPPED))

    def get_resource_usage(self) -> dict:
        """Return current CPU and memory percent (requires psutil)."""
        if HAS_PSUTIL:
            return {
                "cpu_percent": psutil.cpu_percent(interval=0),
                "memory_percent": psutil.virtual_memory().percent,
            }
        return {"cpu_percent": 0.0, "memory_percent": 0.0}

    # ── Internal scheduler ───────────────────────────────────────────

    def _queued_indices(self) -> List[int]:
        return [i for i, r in enumerate(self.runners) if r.state.status == TaskStatus.QUEUED]

    def _can_start_new_task(self) -> bool:
        """Check if concurrency limit and memory limit allow a new task."""
        if self._paused:
            return False
        if self.running_count() >= self.max_concurrent:
            return False
        if self.memory_limit_mb > 0 and HAS_PSUTIL:
            total_mb = self.get_total_task_memory_mb()
            if total_mb > self.memory_limit_mb:
                logger.debug("Task memory %.0f MB > limit %d MB", total_mb, self.memory_limit_mb)
                return False
        return True

    def get_total_task_memory_mb(self) -> float:
        """Sum RSS of all running task subprocesses in MB."""
        total = 0.0
        for r in self.runners:
            if r.state.status == TaskStatus.RUNNING:
                total += r.get_memory_mb()
        return total

    def check_memory_and_adjust(self):
        """If total task memory exceeds the limit, reduce max_concurrent."""
        if self.memory_limit_mb <= 0 or not HAS_PSUTIL:
            return
        n_running = self.running_count()
        if n_running == 0:
            return
        total_mb = self.get_total_task_memory_mb()
        if total_mb > self.memory_limit_mb:
            avg_per_task = total_mb / n_running
            if avg_per_task > 0:
                new_max = max(1, int(self.memory_limit_mb / avg_per_task) - 1)
                if new_max < self.max_concurrent:
                    logger.info("Memory limit reached (%.0f MB / %d MB). "
                                "Reducing max_concurrent: %d -> %d",
                                total_mb, self.memory_limit_mb,
                                self.max_concurrent, new_max)
                    self.max_concurrent = new_max

    def _scheduler_loop(self):
        """Main scheduler loop (runs in background thread)."""
        while not self._stop_event.is_set():
            # 1. Poll all running tasks
            for i, runner in enumerate(self.runners):
                if runner.state.status == TaskStatus.RUNNING:
                    prev_status = runner.state.status
                    prev_progress = runner.state.progress_current
                    runner.poll()

                    if runner.state.status != prev_status and self.on_task_status_changed:
                        self.on_task_status_changed(i, runner.state.status)
                    elif runner.state.progress_current != prev_progress and self.on_task_progress_changed:
                        self.on_task_progress_changed(i)

            # 2. Check memory and adjust concurrency if needed
            self.check_memory_and_adjust()

            # 3. Start new tasks if resources allow
            for idx in self._queued_indices():
                if self._stop_event.is_set():
                    break
                if self._can_start_new_task():
                    self.runners[idx].start()
                    if self.on_task_status_changed:
                        self.on_task_status_changed(idx, TaskStatus.RUNNING)
                else:
                    break  # wait for resources

            # 4. Check if everything is done
            if not self._queued_indices() and self.running_count() == 0:
                self._queue_active = False
                if self.on_queue_finished:
                    self.on_queue_finished()
                break

            self._stop_event.wait(timeout=2.0)


# ── Pre-run checks ───────────────────────────────────────────────────

def _load_yaml_config(path: str) -> dict:
    """Try to load a YAML config file, return dict or empty dict on failure."""
    try:
        with open(path, 'r') as f:
            data = yaml.safe_load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


# Mode classification constants (mirrored from config.py to avoid circular import in some cases)
_LIST_MODES = {'fastq_paired_list', 'fastq_list_block', 'fastq_pair_list_allgpu'}
_GPU_MODES = {'numba_gpu', 'gpu_minimap'}
_GPU_INPUT_MODES = {'fastq_pair_allgpu', 'fastq_pair_list_allgpu'}
_SAM_MODES = {'sam'}
_FASTQ_PAIR_MODES = {'fastq', 'fastq_file_block', 'fastq_pair_allgpu'}
_MERGED_MODES = {'fastq_merged'}


@dataclass
class PreRunCheckResult:
    """Structured result from pre-run checks."""
    file_ok: bool = True
    gpu_needed: bool = False
    gpu_ok: bool = True
    file_errors: List[str] = None
    template_errors: List[str] = None
    compat_warnings: List[str] = None
    dup_warnings: List[str] = None
    exp_warnings: List[str] = None
    exp_infos: List[str] = None
    exp_task_indices: List[int] = None
    checked_templates: List[str] = None

    def __post_init__(self):
        if self.file_errors is None:
            self.file_errors = []
        if self.template_errors is None:
            self.template_errors = []
        if self.compat_warnings is None:
            self.compat_warnings = []
        if self.dup_warnings is None:
            self.dup_warnings = []
        if self.exp_warnings is None:
            self.exp_warnings = []
        if self.exp_infos is None:
            self.exp_infos = []
        if self.exp_task_indices is None:
            self.exp_task_indices = []
        if self.checked_templates is None:
            self.checked_templates = []

    @property
    def all_passed(self) -> bool:
        return self.file_ok and self.gpu_ok


def core_prerun_checks(
    task_defs: List[TaskDefinition],
    mode_overrides: Optional[dict] = None,
    skip_task_indices: Optional[set] = None,
) -> PreRunCheckResult:
    """Run pre-run validation checks on task definitions.

    Checks performed:
    1. File existence (config YAML, R1, R2 -- handles list modes)
    2. Template file existence
    3. Input mode / file type compatibility
    4. Duplicate task names / output dirs
    5. GPU requirement detection
    6. Experimental mode check

    Args:
        task_defs: List of TaskDefinition objects.
        mode_overrides: Dict of override modes, e.g.
            {'ov_mode': 'numba_gpu', 'aln_mode': 'mappy', 'codon_anl_mode': 'numba_gpu'}.
            None or empty dict means follow yaml.
        skip_task_indices: Set of task indices to skip (e.g. imported/skipped rows).

    Returns:
        PreRunCheckResult with all check outcomes.

    Note:
        GPU validation (nvidia-smi / Numba CUDA test) is NOT performed here;
        this function only detects whether GPU is needed. The caller (GUI)
        should run GPU validation separately if gpu_needed is True.
    """
    from config import EXPERIMENTAL_ALN_MODES, EXPERIMENTAL_OV_MODES, EXPERIMENTAL_INPUT_MODES

    result = PreRunCheckResult()
    mode_overrides = mode_overrides or {}
    skip_task_indices = skip_task_indices or set()

    # ── 1. File existence check ──────────────────────────────────
    for i, td in enumerate(task_defs):
        if i in skip_task_indices:
            continue
        label = f"Task {i+1} ({td.task_name})"

        if not td.config_path.strip():
            result.file_errors.append(f"{label}: Config YAML path is empty")
        elif not os.path.isfile(td.config_path):
            result.file_errors.append(f"{label}: Config YAML not found: {td.config_path}")

        # Determine input_mode: per-task override > YAML
        _input_mode = 'fastq'
        if td.input_mode_override:
            _input_mode = td.input_mode_override
        elif td.config_path.strip() and os.path.isfile(td.config_path):
            _cfg_data = _load_yaml_config(td.config_path)
            _input_mode = _cfg_data.get('input_mode', 'fastq')

        if _input_mode in _LIST_MODES:
            _r1_list = td.r1_file_path.strip()
            _r2_list = td.r2_file_path.strip()
            for _list_label, _list_path in [('R1 list', _r1_list), ('R2 list', _r2_list)]:
                if not _list_path:
                    result.file_errors.append(f"{label}: {_list_label} path is empty")
                elif not os.path.isfile(_list_path):
                    result.file_errors.append(f"{label}: {_list_label} not found: {_list_path}")
                else:
                    try:
                        from pe_io import _load_file_list
                        _fq_paths = _load_file_list(_list_path)
                        for _fq in _fq_paths:
                            if not os.path.isfile(_fq):
                                result.file_errors.append(
                                    f"{label}: FASTQ in {_list_label} not found: {_fq}")
                    except Exception as _e:
                        result.file_errors.append(
                            f"{label}: Error reading {_list_label} ({_list_path}): {_e}")
        else:
            if not td.r1_file_path.strip():
                result.file_errors.append(f"{label}: R1 file path is empty")
            elif not os.path.isfile(td.r1_file_path):
                result.file_errors.append(f"{label}: R1 file not found: {td.r1_file_path}")
            if _input_mode != 'fastq_merged':
                if not td.r2_file_path.strip():
                    result.file_errors.append(f"{label}: R2 file path is empty")
                elif not os.path.isfile(td.r2_file_path):
                    result.file_errors.append(f"{label}: R2 file not found: {td.r2_file_path}")

        # Determine if GPU is needed
        if not result.gpu_needed:
            modes = {}
            if td.config_path.strip() and os.path.isfile(td.config_path):
                cfg = _load_yaml_config(td.config_path)
                modes = {
                    'ov_mode': cfg.get('ov_mode', ''),
                    'aln_mode': cfg.get('aln_mode', ''),
                    'codon_anl_mode': cfg.get('codon_anl_mode', ''),
                }
            modes.update(mode_overrides)
            if any(v in _GPU_MODES for v in modes.values()):
                result.gpu_needed = True
            if _input_mode in _GPU_INPUT_MODES:
                result.gpu_needed = True

    # ── 2. Template file check ───────────────────────────────────
    checked_templates = set()
    for i, td in enumerate(task_defs):
        if i in skip_task_indices:
            continue
        if td.config_path.strip() and os.path.isfile(td.config_path):
            _cfg_data = _load_yaml_config(td.config_path)
            _tpl = _cfg_data.get('template_file_path', None)
            if not _tpl:
                label = f"Task {i+1} ({td.task_name})"
                result.file_errors.append(
                    f"{label}: template_file_path is not set in config YAML. "
                    f"This is a required parameter.")
                continue
            if _tpl not in checked_templates:
                checked_templates.add(_tpl)
                if not os.path.isfile(_tpl):
                    result.template_errors.append(f"Template not found: {_tpl}")
    result.checked_templates = sorted(checked_templates)
    result.file_errors.extend(result.template_errors)

    # ── 2b. CDS range vs template length validation ──────────────
    for i, td in enumerate(task_defs):
        if i in skip_task_indices:
            continue
        if not (td.config_path.strip() and os.path.isfile(td.config_path)):
            continue
        _cfg_data = _load_yaml_config(td.config_path)
        _tpl = _cfg_data.get('template_file_path', None)
        if not _tpl or not os.path.isfile(_tpl):
            continue
        # Read template length from FASTA
        try:
            _tpl_len = 0
            with open(_tpl, 'r') as _tf:
                for _line in _tf:
                    _line = _line.strip()
                    if not _line or _line.startswith('>'):
                        continue
                    _tpl_len += len(_line)
            if _tpl_len == 0:
                continue
            label = f"Task {i+1} ({td.task_name})"
            _cds_start = _cfg_data.get('cdn_template_cds_start', 0)
            _cds_end = _cfg_data.get('cdn_template_cds_end', None)
            if _cds_start < 0 or _cds_start >= _tpl_len:
                result.file_errors.append(
                    f"{label}: cdn_template_cds_start ({_cds_start}) is outside "
                    f"template sequence length ({_tpl_len} nt). "
                    f"Valid range: 0 to {_tpl_len - 1}.")
            if _cds_end is not None and _cds_end > _tpl_len:
                result.file_errors.append(
                    f"{label}: cdn_template_cds_end ({_cds_end}) exceeds "
                    f"template sequence length ({_tpl_len} nt). "
                    f"Maximum allowed value: {_tpl_len}.")
            if (_cds_end is not None and _cds_start >= 0
                    and _cds_end <= _cds_start):
                result.file_errors.append(
                    f"{label}: cdn_template_cds_end ({_cds_end}) must be greater "
                    f"than cdn_template_cds_start ({_cds_start}).")
        except Exception:
            pass  # Skip validation if template can't be read

    # ── 3. Input mode / file type compatibility ──────────────────
    for i, td in enumerate(task_defs):
        if i in skip_task_indices:
            continue
        label = f"Task {i+1} ({td.task_name})"
        _im = td.input_mode_override
        if not _im:
            if td.config_path.strip() and os.path.isfile(td.config_path):
                _cfg = _load_yaml_config(td.config_path)
                _im = _cfg.get('input_mode', 'fastq')
            else:
                _im = 'fastq'
        r1 = td.r1_file_path.strip().lower()
        r2 = td.r2_file_path.strip().lower()
        if _im in _SAM_MODES:
            if r1 and not r1.endswith('.sam'):
                result.compat_warnings.append(
                    f"{label}: input_mode='sam' but R1 doesn't end with .sam")
        elif _im in _LIST_MODES:
            for _lbl, _p in [('R1', r1), ('R2', r2)]:
                if _p and not (_p.endswith('.txt') or _p.endswith('.fqlist')
                               or _p.endswith('.list')):
                    result.compat_warnings.append(
                        f"{label}: input_mode='{_im}' expects list files for {_lbl}, "
                        f"but got '{os.path.basename(td.r1_file_path if _lbl == 'R1' else td.r2_file_path)}'")
        elif _im in _FASTQ_PAIR_MODES or _im in _MERGED_MODES:
            if r1 and r1.endswith('.sam'):
                result.compat_warnings.append(
                    f"{label}: input_mode='{_im}' but R1 is a .sam file")

    # ── 4. Duplicate check ───────────────────────────────────────
    name_counts: dict = {}
    for i, td in enumerate(task_defs):
        if i in skip_task_indices:
            continue
        n = td.task_name.strip()
        if n:
            name_counts.setdefault(n, []).append(i + 1)
    for n, rows in name_counts.items():
        if len(rows) > 1:
            result.dup_warnings.append(
                f"Duplicate task name '{n}' in rows: {', '.join(map(str, rows))}")
    dir_counts: dict = {}
    for i, td in enumerate(task_defs):
        if i in skip_task_indices:
            continue
        d = td.base_output_dir.strip()
        if d:
            dir_counts.setdefault(d, []).append(i + 1)
    for d, rows in dir_counts.items():
        if len(rows) > 1:
            result.dup_warnings.append(
                f"Duplicate output dir '{d}' in rows: {', '.join(map(str, rows))}")

    # ── 5. Experimental mode check ──────────────────────────────
    for i, td in enumerate(task_defs):
        if i in skip_task_indices:
            continue
        label = f"Task {i+1} ({td.task_name})"
        _input_mode = td.input_mode_override or 'fastq'
        _cfg = {}
        if not td.input_mode_override and td.config_path.strip() and os.path.isfile(td.config_path):
            _cfg = _load_yaml_config(td.config_path)
            _input_mode = _cfg.get('input_mode', 'fastq')
        if not _cfg and td.config_path.strip() and os.path.isfile(td.config_path):
            _cfg = _load_yaml_config(td.config_path)
        # Detect experimental modes in use
        task_modes = {}
        if _cfg:
            task_modes = {
                'ov_mode': _cfg.get('ov_mode', 'numba_cpu_batch'),
                'aln_mode': _cfg.get('aln_mode', 'mappy'),
                'codon_anl_mode': _cfg.get('codon_anl_mode', 'numba_cpu_para'),
            }
        task_modes.update(mode_overrides)
        task_exp_msgs = []
        if _input_mode in EXPERIMENTAL_INPUT_MODES:
            task_exp_msgs.append(f"{label}: input_mode '{_input_mode}' is experimental (AllGPU pipeline).")
        if task_modes.get('aln_mode', '') in EXPERIMENTAL_ALN_MODES:
            task_exp_msgs.append(f"{label}: aln_mode '{task_modes['aln_mode']}' is experimental.")
        if task_modes.get('ov_mode', '') in EXPERIMENTAL_OV_MODES:
            task_exp_msgs.append(f"{label}: ov_mode '{task_modes['ov_mode']}' is experimental.")
        if not task_exp_msgs:
            continue
        _exp_enabled = bool(_cfg.get('unstable_exp_mode', False))
        if _exp_enabled:
            for msg in task_exp_msgs:
                result.exp_infos.append(f"{msg} (unstable_exp_mode=true, acknowledged)")
        else:
            for msg in task_exp_msgs:
                result.exp_warnings.append(
                    f"{msg} Set unstable_exp_mode: true in YAML to acknowledge.")
            result.exp_task_indices.append(i)

    # Final result
    result.file_ok = len(result.file_errors) == 0
    return result


# ── CSV / TSV helpers ────────────────────────────────────────────────

TASK_CSV_FIELDS = ['task_name', 'config_path', 'base_output_dir', 'r1_file_path', 'r2_file_path',
                   'input_mode_override']


def load_task_definitions_from_csv(file_path: str) -> List[TaskDefinition]:
    """Load task definitions from a CSV or TSV file.

    Expected columns: task_name, config_path, base_output_dir, r1_file_path, r2_file_path
    Optional column: input_mode_override
    """
    tasks: List[TaskDefinition] = []
    delimiter = '\t' if file_path.endswith('.tsv') else ','

    with open(file_path, 'r', newline='') as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        for row in reader:
            task = TaskDefinition(
                task_name=row['task_name'].strip(),
                config_path=row['config_path'].strip(),
                base_output_dir=row['base_output_dir'].strip(),
                r1_file_path=row['r1_file_path'].strip(),
                r2_file_path=row['r2_file_path'].strip(),
                input_mode_override=row.get('input_mode_override', '').strip(),
            )
            tasks.append(task)
    return tasks


def save_task_definitions_to_csv(tasks: List[TaskDefinition], file_path: str):
    """Save task definitions to a CSV or TSV file."""
    delimiter = '\t' if file_path.endswith('.tsv') else ','

    with open(file_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=TASK_CSV_FIELDS, delimiter=delimiter)
        writer.writeheader()
        for task in tasks:
            writer.writerow(asdict(task))


# ── Result CSV helpers ───────────────────────────────────────────────

RESULT_CSV_FIELDS = [
    'task_name', 'config_path', 'base_output_dir', 'r1_file_path', 'r2_file_path',
    'input_mode_override',
    'status', 'output_dir', 'elapsed', 'progress_current', 'progress_total',
    'error_message', 'log_file_path',
]


def save_queue_results_to_csv(runners: list, file_path: str):
    """Save completed queue results to a .csv.rslt file with extended columns."""
    with open(file_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_CSV_FIELDS)
        writer.writeheader()
        for runner in runners:
            td = runner.task_def
            st = runner.state
            elapsed = ""
            if st.start_time and st.end_time:
                secs = int(st.end_time - st.start_time)
                elapsed = f"{secs // 3600}:{(secs % 3600) // 60:02d}:{secs % 60:02d}"
            writer.writerow({
                'task_name': td.task_name,
                'config_path': td.config_path,
                'base_output_dir': td.base_output_dir,
                'r1_file_path': td.r1_file_path,
                'r2_file_path': td.r2_file_path,
                'input_mode_override': td.input_mode_override,
                'status': st.status.value,
                'output_dir': st.output_dir or '',
                'elapsed': elapsed,
                'progress_current': st.progress_current,
                'progress_total': st.progress_total,
                'error_message': st.error_message or '',
                'log_file_path': st.log_file_path or '',
            })


def load_queue_results_from_csv(file_path: str) -> List[dict]:
    """Load queue results from a .csv.rslt file. Returns list of row dicts."""
    results: List[dict] = []
    with open(file_path, 'r', newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            results.append(row)
    return results


# ── Session logging helpers ──────────────────────────────────────────

def update_session_status(status_path: str, log_path: str, queue: 'TaskQueue'):
    """Write/update the .tmsession file with current task status table and append to .tmlog.

    Called periodically (~every 6s) by the GUI during queue execution.
    The GUI starts each log with _start_session_log.
    """
    if not status_path or not queue:
        return
    try:
        lines = []
        lines.append(f"Session status as of {time.strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"Queue active: {not queue.is_finished()}")
        lines.append("")

        # Header
        lines.append(f"{'#':>3}  {'Task Name':<25} {'Status':<12} {'Progress':<20} "
                     f"{'Speed':>10} {'ETA':>8}  {'Run Folder'}")
        lines.append("-" * 110)

        for i, runner in enumerate(queue.runners):
            st = runner.state
            td = runner.task_def
            # Progress
            if st.progress_total > 0:
                pct = st.progress_current / st.progress_total * 100
                prog = f"{st.progress_current:,}/{st.progress_total:,} ({pct:.1f}%)"
            else:
                prog = "-"
            # Speed
            speed = "-"
            eta = "-"
            if st.status == TaskStatus.RUNNING and st.progress_current > 0:
                rate = runner.get_recent_speed(5)
                if rate and rate > 0:
                    speed = f"{rate:.1f} rp/s"
                    rem = int((st.progress_total - st.progress_current) / rate)
                    if rem >= 3600:
                        eta = f"{rem // 3600}:{(rem % 3600) // 60:02d}:{rem % 60:02d}"
                    elif rem >= 60:
                        eta = f"{rem // 60}:{rem % 60:02d}"
                    else:
                        eta = f"0:{rem:02d}"
            run_folder = os.path.basename(st.output_dir) if st.output_dir else "-"
            lines.append(f"{i+1:>3}  {td.task_name:<25} {st.status.value:<12} {prog:<20} "
                         f"{speed:>10} {eta:>8}  {run_folder}")

        lines.append("")
        # Summary
        running = queue.running_count()
        done = queue.completed_count()
        failed = queue.failed_count()
        total = len(queue.runners)
        lines.append(f"Running: {running}  Completed: {done}  Failed: {failed}  Total: {total}")

        with open(status_path, 'w') as f:
            f.write("\n".join(lines) + "\n")
    except Exception:
        pass

    # Append a progress snapshot to .tmlog
    if log_path:
        try:
            running = queue.running_count()
            done = queue.completed_count()
            failed = queue.failed_count()
            with open(log_path, 'a') as f:
                f.write(f"[{time.strftime('%H:%M:%S')}] "
                        f"Running={running} Done={done} Failed={failed}\n")
        except Exception:
            pass


def finalize_session_log(log_path: str, status_path: str, queue: 'TaskQueue', clean: bool):
    """Finalize .tmlog and remove .tmsession if queue completed cleanly.

    Args:
        log_path: Path to the .tmlog file.
        status_path: Path to the .tmsession file.
        queue: The TaskQueue instance.
        clean: True if queue finished normally (not interrupted).
    """
    if not queue:
        return
    failed = queue.failed_count()
    stopped = sum(1 for r in queue.runners
                  if r.state.status == TaskStatus.STOPPED)

    # Final log entry
    if log_path:
        try:
            with open(log_path, 'a') as f:
                f.write(f"\n{'=' * 60}\n")
                f.write(f"Session ended: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Completed: {queue.completed_count()}\n")
                f.write(f"Failed: {failed}\n")
                f.write(f"Stopped: {stopped}\n")
                if clean and failed == 0 and stopped == 0:
                    f.write("Result: ALL TASKS COMPLETED SUCCESSFULLY\n")
                else:
                    f.write("Result: SOME TASKS DID NOT COMPLETE\n")
        except Exception:
            pass

    # Delete .tmsession if everything succeeded
    if clean and failed == 0 and stopped == 0 and status_path:
        try:
            os.remove(status_path)
        except OSError:
            pass
