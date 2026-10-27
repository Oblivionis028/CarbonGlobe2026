from pathlib import Path
import tempfile
import threading
import time
import unittest
import ctypes
from ctypes import wintypes

from io_support import read_json, write_json


class AtomicLoggingTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="v2_io_test_")
        self.path = Path(self.directory.name) / "state.json"

    def tearDown(self):
        self.directory.cleanup()

    def test_readers_only_observe_complete_json_documents(self):
        write_json(self.path, {"sequence": 0, "payload": [0] * 100})
        errors = []
        def reader():
            try:
                for _ in range(120):
                    value = read_json(self.path)
                    self.assertTrue(all(v == value["sequence"] for v in value["payload"]))
            except BaseException as error:
                errors.append(error)
        readers = [threading.Thread(target=reader) for _ in range(3)]
        for thread in readers:
            thread.start()
        for i in range(40):
            write_json(self.path, {"sequence": i, "payload": [i] * 100})
        for thread in readers:
            thread.join()
        self.assertEqual(errors, [])

    def test_writer_retries_a_real_windows_reader_that_blocks_replacement(self):
        write_json(self.path, {"sequence": 0})
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
        k.CreateFileW.restype = wintypes.HANDLE
        k.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = k.CreateFileW(str(self.path), 0x80000000, 1 | 2, None, 3, 0x80, None)
        self.assertNotEqual(handle, ctypes.c_void_p(-1).value)
        release = threading.Thread(target=lambda: (time.sleep(.25), k.CloseHandle(handle)))
        release.start()
        write_json(self.path, {"sequence": 1})
        release.join()
        self.assertEqual(read_json(self.path)["sequence"], 1)


if __name__ == "__main__":
    unittest.main()
