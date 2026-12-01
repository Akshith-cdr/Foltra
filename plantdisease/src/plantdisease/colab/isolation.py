"""Linux-only filesystem confinement used by local bundle/notebook self-tests."""

import ctypes
import os
import platform
from pathlib import Path

from plantdisease.errors import DataError


def restrict_filesystem() -> int:
    """Allow runtime /tmp and system files; deny /home, including the real checkout/data."""
    if platform.system() != "Linux" or platform.machine() not in {"x86_64", "aarch64"}:
        raise DataError("The isolation self-test requires Linux Landlock support.")
    libc = ctypes.CDLL(None, use_errno=True)
    abi = libc.syscall(444, 0, 0, 1)
    if abi < 1:
        raise DataError(
            f"Landlock unavailable, errno={ctypes.get_errno()}; no isolation claimed."
        )

    class Ruleset(ctypes.Structure):
        _fields_ = [("handled_access_fs", ctypes.c_uint64)]

    class PathRule(ctypes.Structure):
        _pack_ = 1
        _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]

    # ABI 1 filesystem operations suffice to deny all file reads/executes/listing in /home.
    access = (1 << (15 if abi >= 3 else 14 if abi >= 2 else 13)) - 1
    rules = Ruleset(access)
    fd = libc.syscall(444, ctypes.byref(rules), ctypes.sizeof(rules), 0)
    if fd < 0:
        raise DataError(f"Cannot create Landlock rules, errno={ctypes.get_errno()}.")
    try:
        for name in [
            "usr",
            "lib",
            "lib64",
            "bin",
            "sbin",
            "etc",
            "dev",
            "proc",
            "sys",
            "tmp",
            "run",
            "opt",
        ]:
            path = Path("/") / name
            if not path.exists():
                continue
            parent = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                rule = PathRule(access, parent)
                if libc.syscall(445, fd, 1, ctypes.byref(rule), 0):
                    raise DataError(f"Cannot add Landlock rule for {path}.")
            finally:
                os.close(parent)
        if libc.prctl(38, 1, 0, 0, 0) or libc.syscall(446, fd, 0):
            raise DataError(f"Cannot enforce Landlock, errno={ctypes.get_errno()}.")
    finally:
        os.close(fd)
    return int(abi)
