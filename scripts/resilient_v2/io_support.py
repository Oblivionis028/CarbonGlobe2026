"""Windows-safe publication only; no changes to training or checkpoint values."""
from __future__ import annotations
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import tempfile
import time

TRANSIENT = {5, 32, 33}


def read_text_shared(path):
    path = Path(path)
    if os.name != "nt":
        return path.read_text(encoding="utf-8")
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    k.CreateFileW.restype = wintypes.HANDLE
    k.ReadFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
    k.ReadFile.restype = wintypes.BOOL
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    # Permit atomic replacement while this process reads the old snapshot.
    handle = k.CreateFileW(str(path), 0x80000000, 1 | 2 | 4, None, 3, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        parts = []
        while True:
            buffer = ctypes.create_string_buffer(65536)
            count = wintypes.DWORD()
            if not k.ReadFile(handle, buffer, len(buffer), ctypes.byref(count), None):
                raise ctypes.WinError(ctypes.get_last_error())
            if not count.value:
                break
            parts.append(buffer.raw[:count.value])
        return b"".join(parts).decode("utf-8")
    finally:
        k.CloseHandle(handle)


def read_json(path):
    return json.loads(read_text_shared(path))


def replace_retry(temporary, target, attempts=35):
    for attempt in range(attempts):
        try:
            os.replace(temporary, target)
            return
        except PermissionError as error:
            if getattr(error, "winerror", None) not in TRANSIENT or attempt + 1 == attempts:
                raise
            time.sleep(min(.02 * (attempt + 1), .2))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=path.name + f".{os.getpid()}.", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
        replace_retry(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def install(root):
    import sys
    sys.path.insert(0, str(Path(root) / "src"))
    import carbonglobe.core as core
    core.write_json = write_json
    core.read_json = read_json
    import carbonglobe.v2_closeout as v2
    v2.write_json = write_json
    v2.read_json = read_json
    original_progress = v2.progress

    def progress(*args, **kwargs):
        try:
            return original_progress(*args, **kwargs)
        except PermissionError as error:
            if getattr(error, "winerror", None) not in TRANSIENT:
                raise
            print("Progress display temporarily locked; training continues: " + str(error), flush=True)

    v2.progress = progress
    original_save = v2.atomic_save

    def checkpoint(*args, **kwargs):
        for attempt in range(10):
            try:
                return original_save(*args, **kwargs)
            except PermissionError as error:
                if getattr(error, "winerror", None) not in TRANSIENT or attempt == 9:
                    raise
                time.sleep(.2)

    v2.atomic_save = checkpoint
    return v2
