"""Command-line runs close the database pool before Python shuts down (change 0042, Python 3.15)."""
import os
import subprocess
import sys


def test_command_line_runs_exit_without_a_shutdown_traceback():
    """Without the atexit close in app.db, Python 3.15 prints a PythonFinalizationError trace from the pool's
    __del__ after the real output of evals and backup runs."""
    done = subprocess.run([sys.executable, "-c", "from app import db; print(db.one('SELECT 1 AS ok')['ok'])"],
                          capture_output=True, text=True, timeout=60, cwd=os.path.dirname(os.path.dirname(__file__)))
    assert done.returncode == 0 and done.stdout.strip() == "1"
    assert "Traceback" not in done.stderr and "Finalization" not in done.stderr
