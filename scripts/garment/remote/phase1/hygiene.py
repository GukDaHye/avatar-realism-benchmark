"""Input photos exist on the server only while a job runs: tmp/inputs/<job_id>/ is removed on success, error and signals."""
import contextlib
import os
import shutil
import signal
import sys
import time
import uuid

STAGING = os.environ.get("GARMENT_STAGING_DIR", "/home/higgs/garment-bench/tmp/inputs")


def residuals(root=None):
    root = root or STAGING
    return sum(len(f) for _, _, f in os.walk(root))


def sweep_dead_jobs(root=None):
    """Remove folders of jobs whose process no longer exists: SIGKILL and power loss cannot be caught."""
    root = root or STAGING
    n = 0
    for d in os.listdir(root) if os.path.isdir(root) else []:
        pid = d.rsplit("-pid", 1)[-1]
        if pid.isdigit() and not os.path.exists(f"/proc/{pid}"):
            shutil.rmtree(os.path.join(root, d), ignore_errors=True)
            n += 1
    return n


@contextlib.contextmanager
def staged_job(label, root=None):
    """Yields the private staging folder of this job and always deletes it."""
    root = root or STAGING
    os.makedirs(root, exist_ok=True)
    sweep_dead_jobs(root)
    job = os.path.join(root, f"{label}-{time.strftime('%H%M%S')}-{uuid.uuid4().hex[:6]}-pid{os.getpid()}")
    old = {}

    def stop(sig, _):
        sys.exit(128 + sig)  # SystemExit runs the finally block
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        old[s] = signal.signal(s, stop)
    try:
        os.makedirs(job, mode=0o700)
        yield job
    finally:
        shutil.rmtree(job, ignore_errors=True)
        for s, h in old.items():
            signal.signal(s, h)
        if os.path.exists(job):
            raise RuntimeError(f"staging folder could not be deleted: {job}")
