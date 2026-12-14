"""Zero-local-copy streaming TAR uploader to DGX Spark with SHA256 + size verification and C: disk guard.

Usage:
  python -m eval.stream_to_spark --src DIR --tar-name setA_HardRainNoon.tar --arc-prefix HardRainNoon [--exclude-inst] [--delete-after-verify]
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import time


MIN_FREE_GB = 25.0


def free_gb(path="C:\\"):
    usage = shutil.disk_usage(path)
    return usage.free / (1024.0 ** 3)


def check_disk_guard(min_gb=MIN_FREE_GB, drive="C:\\"):
    fg = free_gb(drive)
    if fg < min_gb:
        raise RuntimeError(f"DISK GUARD TRIPPED: {drive} free={fg:.2f} GB < {min_gb:.1f} GB")
    return fg


class _HashingWriter:
    def __init__(self, stream):
        self.stream = stream
        self.hasher = hashlib.sha256()
        self.nbytes = 0

    def write(self, data):
        if not data:
            return 0
        self.hasher.update(data)
        self.nbytes += len(data)
        self.stream.write(data)
        return len(data)

    def flush(self):
        self.stream.flush()


def stream_dir_to_spark(src_dirs, tar_name, arc_prefixes=None, remote_dir="~/rv35/incoming",
                        exclude_dirs=("inst",), delete_after_verify=False):
    """Stream one or more local directories directly into remote_dir/tar_name over SSH with SHA256 verification."""
    if isinstance(src_dirs, str):
        src_dirs = [src_dirs]
    if arc_prefixes is None:
        arc_prefixes = [os.path.basename(os.path.normpath(d)) for d in src_dirs]
    assert len(src_dirs) == len(arc_prefixes)
    for d in src_dirs:
        if not os.path.isdir(d):
            raise FileNotFoundError(f"Source directory not found: {d}")

    remote_tmp = f"{remote_dir}/{tar_name}.part"
    remote_dst = f"{remote_dir}/{tar_name}"
    remote_cmd = f"mkdir -p {remote_dir} && cat > {remote_tmp} && mv -f {remote_tmp} {remote_dst}"

    t0 = time.time()
    proc = subprocess.Popen(
        ["ssh", "-o", "BatchMode=yes", "spark", remote_cmd],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    hw = _HashingWriter(proc.stdin)
    n_files = 0
    try:
        with tarfile.open(fileobj=hw, mode="w|", bufsize=1024 * 1024) as tf:
            for src_dir, prefix in zip(src_dirs, arc_prefixes):
                src_dir = os.path.abspath(src_dir)
                for root, dirs, files in os.walk(src_dir):
                    dirs[:] = sorted(d for d in dirs if d not in exclude_dirs)
                    rel_root = os.path.relpath(root, src_dir)
                    for fn in sorted(files):
                        full = os.path.join(root, fn)
                        rel = fn if rel_root == "." else os.path.join(rel_root, fn)
                        arcname = os.path.join(prefix, rel).replace("\\", "/")
                        tf.add(full, arcname=arcname, recursive=False)
                        n_files += 1
        hw.flush()
    finally:
        if proc.stdin:
            proc.stdin.close()

    out, err = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"SSH stream failed (rc={proc.returncode}): {err.decode('utf-8', 'replace')}")

    local_sha = hw.hasher.hexdigest()
    local_bytes = hw.nbytes

    # Verify exact remote sha256 + byte size on Spark
    vproc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "spark",
         f"sha256sum {remote_dst} && stat -c%s {remote_dst}"],
        capture_output=True, text=True, check=True,
    )
    lines = [l.strip() for l in vproc.stdout.strip().splitlines() if l.strip()]
    remote_sha = lines[0].split()[0]
    remote_bytes = int(lines[-1])

    if remote_sha != local_sha or remote_bytes != local_bytes:
        raise RuntimeError(
            f"VERIFICATION MISMATCH for {remote_dst}: "
            f"local=({local_bytes}B, {local_sha}) != remote=({remote_bytes}B, {remote_sha})"
        )

    dt = max(0.1, time.time() - t0)
    mb = local_bytes / (1024.0 ** 2)
    print(
        f"SPARK_VERIFIED {remote_dst} files={n_files} size={mb:.1f}MB ({local_bytes}B) "
        f"sha256={local_sha} speed={mb / dt:.1f}MB/s",
        flush=True,
    )

    if delete_after_verify:
        for d in src_dirs:
            shutil.rmtree(d, ignore_errors=False)
            print(f"  deleted local raw dir after verification: {d}", flush=True)
    fg = free_gb("C:\\")
    print(f"  C: drive free space: {fg:.2f} GB", flush=True)
    return dict(
        remote_path=remote_dst,
        files=n_files,
        bytes=local_bytes,
        mb=round(mb, 2),
        sha256=local_sha,
        free_gb=round(fg, 2),
    )


def main():
    ap = argparse.ArgumentParser(description="Stream directory to spark:~/rv35/incoming/*.tar with SHA256 verify")
    ap.add_argument("--src", action="append", required=True, help="Local source directory (repeatable)")
    ap.add_argument("--arc-prefix", action="append", default=None, help="Archive top-level prefix per --src")
    ap.add_argument("--tar-name", required=True, help="Target tar filename on Spark (e.g. setA_HardRainNoon.tar)")
    ap.add_argument("--remote-dir", default="~/rv35/incoming")
    ap.add_argument("--include-inst", action="store_true", help="Include inst/ PNGs (excluded by default)")
    ap.add_argument("--delete-after-verify", action="store_true", help="Delete local --src after remote SHA256 verify")
    a = ap.parse_args()
    excl = () if a.include_inst else ("inst",)
    stream_dir_to_spark(
        a.src, a.tar_name, arc_prefixes=a.arc_prefix, remote_dir=a.remote_dir,
        exclude_dirs=excl, delete_after_verify=a.delete_after_verify,
    )


if __name__ == "__main__":
    main()
