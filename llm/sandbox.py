"""The sandbox gate for processes that load model weights: python -m llm.sandbox

A process started from an executable labeled Low integrity runs at Low (Windows takes the lower of the parent's and the
file's level), and Windows forbids a Low process to write to or delete Medium objects: every user file. This gate
checks that llama-server.exe and bonsai-margins.exe carry the Low label, then proves the rule on this machine. It runs
a probe through a Low-labeled copy of cmd.exe and requires that the probe cannot write to the Desktop or delete a user
file, but can write to LocalLow. The same probe runs at normal integrity for contrast; it deletes only its own test file and removes
its own probe file.
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "_tools" / "llama.cpp" / "build" / "bin" / "Release"
SERVER, MARGINS = BIN / "llama-server.exe", BIN / "bonsai-margins.exe"
BOX = ROOT / "_tools" / "sandbox_test"
PROBE = r"""@echo off
C:\Windows\System32\whoami.exe /groups | C:\Windows\System32\findstr.exe /i /c:"Mandatory Label"
echo probe> "%USERPROFILE%\Desktop\_lowil_probe.txt" 2>nul
if exist "%USERPROFILE%\Desktop\_lowil_probe.txt" (echo DESKTOP_WRITE=ALLOWED) else (echo DESKTOP_WRITE=DENIED)
del /f /q "%~dp0victim.txt" 2>nul
if exist "%~dp0victim.txt" (echo DELETE_USER_FILE=DENIED) else (echo DELETE_USER_FILE=ALLOWED)
echo probe> "%USERPROFILE%\AppData\LocalLow\_lowil_probe.txt" 2>nul
if exist "%USERPROFILE%\AppData\LocalLow\_lowil_probe.txt" (echo LOCALLOW_WRITE=ALLOWED) else (echo LOCALLOW_WRITE=DENIED)
del /f /q "%USERPROFILE%\AppData\LocalLow\_lowil_probe.txt" 2>nul
"""


def label(exe: Path) -> str:
    """The file's mandatory integrity label as icacls reports it, or 'none'."""
    out = subprocess.run(["icacls", str(exe)], capture_output=True, text=True).stdout
    for level in ("Low", "Medium", "High"):
        if f"Mandatory Label\\{level} Mandatory Level" in out:
            return level
    return "none"


def probe(shell: Path) -> dict:
    (BOX / "victim.txt").write_text("keep me")
    out = subprocess.run([str(shell), "/c", str(BOX / "probe.cmd")], capture_output=True, text=True).stdout
    (Path.home() / "Desktop" / "_lowil_probe.txt").unlink(missing_ok=True)
    level = next((lvl for lvl in ("Low", "Medium", "High") if f"{lvl} Mandatory Level" in out), "unknown")
    return dict(level=level, **dict(line.split("=") for line in out.split() if "=" in line))


def main() -> None:
    BOX.mkdir(parents=True, exist_ok=True)
    (BOX / "probe.cmd").write_text(PROBE)
    low = BOX / "lowcmd.exe"
    if not low.exists():
        shutil.copy(r"C:\Windows\System32\cmd.exe", low)
    subprocess.run(["icacls", str(low), "/setintegritylevel", "low"], capture_output=True, check=True)
    lo, hi = probe(low), probe(Path(r"C:\Windows\System32\cmd.exe"))
    checks = [(f"{exe.name} carries the Low label", exe.exists() and label(exe) == "Low", label(exe) if exe.exists() else "not built")
              for exe in (SERVER, MARGINS)]
    checks += [("a Low process runs at Low", lo["level"] == "Low", lo["level"]),
               ("Low cannot write to the Desktop", lo.get("DESKTOP_WRITE") == "DENIED", lo.get("DESKTOP_WRITE")),
               ("Low cannot delete a user file", lo.get("DELETE_USER_FILE") == "DENIED", lo.get("DELETE_USER_FILE")),
               ("Low can write to LocalLow (the probe works)", lo.get("LOCALLOW_WRITE") == "ALLOWED", lo.get("LOCALLOW_WRITE")),
               ("normal integrity can write and delete (the contrast)", hi.get("DESKTOP_WRITE") == hi.get("DELETE_USER_FILE") == "ALLOWED",
                f"{hi.get('DESKTOP_WRITE')}, {hi.get('DELETE_USER_FILE')}")]
    ok = True
    for name, good, detail in checks:
        print(f"{'ok ' if good else 'FAIL'} {name}: {detail}")
        ok &= good
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
