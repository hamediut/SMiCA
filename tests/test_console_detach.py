"""
Test that the packaged app can still print after it detaches from its console.

The packaged app calls detach_console() (main.py) at startup to hide its console window.
Before the fix, every print() after that raised OSError [WinError 6] "The handle is
invalid", so REV/RES - which printed progress messages up to v0.5.0 - failed in the
installed app while working from source (where the console is still there).

The check runs in a separate Python process that gets a console of its own (hidden), so
detaching it does not touch the console pytest runs in.
"""

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

# Runs in the child process. It writes "ok" or the error to the file given as argument,
# because after detaching, its own output goes nowhere.
CHILD_CODE = r'''
import sys, traceback
result_file = sys.argv[1]
try:
    from src.micro_gui.main import detach_console
    detach_console()
    print("Calculating S2 and F2 for the whole volume ...")  # as REV/RES did
    print("specks removed ≤ 1, χ = -3", flush=True)  # text outside cp1252
    sys.stderr.write("progress bar\n")  # as tqdm does
    sys.stderr.flush()
    outcome = "ok"
except Exception:
    outcome = traceback.format_exc()
with open(result_file, "w", encoding="utf-8") as f:
    f.write(outcome)
'''


@pytest.mark.skipif(sys.platform != "win32", reason="FreeConsole is Windows only")
def test_print_works_after_detaching_the_console(tmp_path):
    result_file = tmp_path / "result.txt"

    startupinfo = subprocess.STARTUPINFO()
    startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startupinfo.wShowWindow = 0  # SW_HIDE: no window pops up during the test
    subprocess.run(
        [sys.executable, "-c", CHILD_CODE, str(result_file)],
        cwd=REPO_ROOT,
        creationflags=subprocess.CREATE_NEW_CONSOLE,
        startupinfo=startupinfo,
        timeout=300,
    )

    assert result_file.read_text(encoding="utf-8") == "ok"
