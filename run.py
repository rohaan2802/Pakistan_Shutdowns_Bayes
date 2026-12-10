#!/usr/bin/env python3
"""Cross-platform launcher for the Pakistan internet-shutdowns study.

It never installs blindly. On every start it:

  1. finds a Python 3.11+ interpreter,
  2. reuses an existing .venv (creating one only when needed),
  3. reads requirements.txt and checks each pinned package,
  4. installs only the packages that are missing or at the wrong version,
  5. configures the PyTensor C++ backend, matplotlib, Jupyter and encoding,
  6. verifies the imports, then shows a small demo menu.

Usage:
    python run.py              setup (only what is missing) + menu
    python run.py --setup      check, install, configure, stop
    python run.py --demo       one live ITS fit for E2 Pakistan
    python run.py --verify     saved-result consistency tests
    python run.py --summary    console briefing from saved evidence
    python run.py --serve      serve docs/ on http://127.0.0.1:8766
    python run.py --env        print the resolved environment

Python itself has to be present. On Windows, run.bat can install Python 3.12
when it is missing, then calls this script for the dependency check.
"""

from __future__ import annotations

import argparse
import importlib.metadata as metadata
import json
import os
import re
import shutil
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
REQUIREMENTS = ROOT / "requirements.txt"
MIN_PYTHON = (3, 11)
IS_WINDOWS = os.name == "nt"
CORE_MODULES = ("pymc", "pytensor", "arviz", "numpy", "pandas", "scipy", "matplotlib", "xarray", "requests")


def say(message: str = "") -> None:
    print(message, flush=True)


def venv_python(venv: Path = VENV) -> Path:
    return venv / ("Scripts/python.exe" if IS_WINDOWS else "bin/python")


def inside_project_venv() -> bool:
    try:
        return Path(sys.executable).resolve() == venv_python().resolve()
    except OSError:
        return False


# --------------------------------------------------------------------------
# interpreter discovery
# --------------------------------------------------------------------------
def probe(command: list[str]) -> tuple[int, int, int] | None:
    """Return the interpreter version when the command runs, else None."""
    try:
        result = subprocess.run(
            command + ["-c", "import sys;print('%d.%d.%d' % sys.version_info[:3])"],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    try:
        return tuple(int(part) for part in result.stdout.strip().split("."))  # type: ignore[return-value]
    except ValueError:
        return None


def python_candidates() -> list[list[str]]:
    candidates: list[list[str]] = [[sys.executable]]
    for name in ("python3.13", "python3.12", "python3.11", "python3", "python"):
        found = shutil.which(name)
        if found:
            candidates.append([found])
    if IS_WINDOWS:
        launcher = shutil.which("py")
        if launcher:
            candidates.extend([[launcher, "-3.13"], [launcher, "-3.12"], [launcher, "-3.11"], [launcher, "-3"]])
    return candidates


def find_base_python() -> list[str] | None:
    for candidate in python_candidates():
        version = probe(candidate)
        if version and version >= MIN_PYTHON:
            return candidate
    return None


def ensure_venv() -> int:
    """Create .venv when it is missing, then continue inside it."""
    if inside_project_venv():
        return 0

    target = venv_python()
    version = probe([str(target)]) if target.exists() else None
    if version and version >= MIN_PYTHON:
        return reexec(target)

    base = find_base_python()
    if not base:
        say("[ERROR] Python 3.11+ was not found. Install it from https://www.python.org/downloads/")
        say("        Windows: run.bat can install Python 3.12 automatically.")
        return 1

    say(f"[setup] Creating .venv with {base[-1] if len(base) > 1 else base[0]} ...")
    result = subprocess.run(base + ["-m", "venv", str(VENV)])
    if result.returncode != 0 or not venv_python().exists():
        say("[ERROR] Could not create .venv. Remove the folder and try again.")
        return 1
    return reexec(venv_python())


def reexec(python: Path) -> int:
    command = [str(python), str(Path(__file__).resolve()), *sys.argv[1:]]
    say(f"[setup] Using the project environment: {python}")
    return subprocess.call(command, cwd=str(ROOT))


# --------------------------------------------------------------------------
# dependency check: read pins, compare with what is installed
# --------------------------------------------------------------------------
PIN_RE = re.compile(r"^(?P<name>[A-Za-z0-9_.\-]+)(?:\[(?P<extras>[^\]]+)\])?\s*==\s*(?P<version>[^\s;#]+)")


def read_pins() -> tuple[list[tuple[str, str]], list[str]]:
    pinned: list[tuple[str, str]] = []
    freeform: list[str] = []
    if not REQUIREMENTS.exists():
        return pinned, freeform
    for raw in REQUIREMENTS.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        match = PIN_RE.match(line)
        if match:
            pinned.append((match.group("name"), match.group("version")))
        else:
            freeform.append(line)
    return pinned, freeform


def version_tuple(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", text))


def install_state(name: str, wanted: str) -> str:
    try:
        current = metadata.version(name)
    except metadata.PackageNotFoundError:
        return "missing"
    return "ok" if version_tuple(current) == version_tuple(wanted) else f"{current} -> {wanted}"


def ensure_pip(python: Path) -> bool:
    if subprocess.run([str(python), "-m", "pip", "--version"], capture_output=True).returncode == 0:
        return True
    say("[setup] pip is missing in .venv; bootstrapping it ...")
    return subprocess.run([str(python), "-m", "ensurepip", "--upgrade"], capture_output=True).returncode == 0


def install_missing(python: Path) -> int:
    pinned, freeform = read_pins()
    if not pinned and not freeform:
        say("[setup] requirements.txt is empty or missing; nothing to install.")
        return 0

    wanted: list[str] = []
    for name, version in pinned:
        state = install_state(name, version)
        if state != "ok":
            say(f"[setup]   {name:<14} {state}")
            wanted.append(f"{name}=={version}")
    for line in freeform:
        name = re.split(r"[<>=!~\[; ]", line, 1)[0]
        if not name:
            continue
        try:
            metadata.version(name)
        except metadata.PackageNotFoundError:
            say(f"[setup]   {line:<28} missing")
            wanted.append(line)

    if not wanted:
        say(f"[setup] All {len(pinned)} pinned packages are already installed and match requirements.txt.")
        return 0

    if not ensure_pip(python):
        say("[ERROR] pip is unavailable, so the missing packages cannot be installed.")
        return 1

    say(f"[setup] Installing {len(wanted)} missing package(s); existing ones are left untouched ...")
    command = [str(python), "-m", "pip", "install", "--disable-pip-version-check", "--no-input", *wanted]
    if subprocess.run(command, cwd=str(ROOT)).returncode != 0:
        say("[ERROR] pip install failed. Check the internet connection, then run again.")
        return 1
    return 0


# --------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------
def child_env() -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env["PYTHONHASHSEED"] = "0"
    env["MPLBACKEND"] = "Agg"
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    have_compiler = any(shutil.which(tool) for tool in ("g++", "clang++", "cl"))
    if have_compiler:
        env.pop("PYTENSOR_FLAGS", None)
    else:
        env["PYTENSOR_FLAGS"] = "cxx="
    return env


def configure(python: Path) -> None:
    if not any(shutil.which(tool) for tool in ("g++", "clang++", "cl")):
        say("[setup] No C++ compiler found: PyTensor will run in slower pure-Python mode.")
    else:
        say("[setup] C++ compiler found: PyTensor can compile its fast C backend.")

    if subprocess.run([str(python), "-c", "import ipykernel"], capture_output=True).returncode == 0:
        result = subprocess.run(
            [str(python), "-m", "ipykernel", "install", "--sys-prefix",
             "--name", "bda-shutdowns", "--display-name", "Python (bda-shutdowns)"],
            capture_output=True,
            text=True,
        )
        say("[setup] Jupyter kernel bda-shutdowns " + ("registered." if result.returncode == 0 else "could not be registered (not fatal)."))


def verify(python: Path) -> int:
    code = (
        "import importlib.util\n"
        "mods = " + repr(list(CORE_MODULES)) + "\n"
        "missing = [m for m in mods if importlib.util.find_spec(m) is None]\n"
        "if missing:\n"
        "    print('missing imports: ' + ', '.join(missing)); raise SystemExit(1)\n"
        "import pymc, pytensor, arviz, numpy, pandas\n"
        "print('PyMC', pymc.__version__, '| PyTensor', pytensor.__version__, '| ArviZ', arviz.__version__,\n"
        "      '| NumPy', numpy.__version__, '| pandas', pandas.__version__)\n"
    )
    result = subprocess.run([str(python), "-c", code], cwd=str(ROOT), env=child_env())
    if result.returncode != 0:
        say("[ERROR] The environment is incomplete. Re-run `python run.py --setup`.")
        return 1
    return 0


def setup(python: Path) -> int:
    version = probe([str(python)])
    label = ".".join(str(part) for part in version) if version else "unknown"
    say(f"[setup] Python {label} | project {ROOT}")
    if install_missing(python) != 0:
        return 1
    configure(python)
    return verify(python)


# --------------------------------------------------------------------------
# actions
# --------------------------------------------------------------------------
def run_script(python: Path, *arguments: str) -> int:
    return subprocess.call([str(python), *arguments], cwd=str(ROOT), env=child_env())


def serve_site(python: Path, port: int) -> int:
    docs = ROOT / "docs"
    if not docs.is_dir():
        say("[ERROR] docs/ was not found.")
        return 1
    url = f"http://127.0.0.1:{port}/index.html"
    say(f"[site] Serving {docs} at {url}")
    say("[site] Press Ctrl+C to stop.")
    server = subprocess.Popen([str(python), "-m", "http.server", str(port), "--bind", "127.0.0.1"], cwd=str(docs))
    time.sleep(0.8)
    try:
        webbrowser.open(url)
    except Exception:
        pass
    try:
        return server.wait()
    except KeyboardInterrupt:
        server.terminate()
        return 0


def environment_report(python: Path) -> int:
    return run_script(python, "-c", (
        "import sys, os, shutil\n"
        "import pymc, pytensor, arviz, numpy, pandas, scipy, matplotlib, numpyro\n"
        "print('interpreter :', sys.executable)\n"
        "print('python      :', sys.version.split()[0])\n"
        "print('pymc        :', pymc.__version__)\n"
        "print('pytensor    :', pytensor.__version__, '| compiler:', shutil.which('g++') or shutil.which('clang++') or 'none (pure-Python mode)')\n"
        "print('arviz/numpy :', arviz.__version__, '/', numpy.__version__)\n"
        "print('pandas/scipy:', pandas.__version__, '/', scipy.__version__)\n"
        "print('matplotlib  :', matplotlib.__version__)\n"
        "print('numpyro     :', numpyro.__version__)\n"
        "print('backend     :', os.environ.get('PYTENSOR_FLAGS') or 'C compiler enabled')\n"
    ))


def menu(python: Path) -> int:
    options = {
        "1": ("Project summary from saved evidence (fast)", lambda: run_script(python, str(ROOT / "src/project_summary.py"))),
        "2": ("Saved-result consistency tests (fast)", lambda: run_script(python, "-m", "unittest", "tests.test_saved_results")),
        "3": ("Live ITS demo: one Bayesian fit, E2 Pakistan (~40 s)", lambda: run_script(python, str(ROOT / "demo_its.py"))),
        "4": ("Serve the project website locally", lambda: serve_site(python, 8766)),
        "5": ("Environment report (versions and backend)", lambda: environment_report(python)),
        "6": ("Exit", lambda: 0),
    }
    while True:
        say()
        say("=" * 60)
        say("  Internet Shutdowns in Pakistan - Bayesian Counterfactuals")
        say("=" * 60)
        for key, (label, _) in options.items():
            say(f"  {key}. {label}")
        say()
        try:
            choice = input(" Select 1-6: ").strip()
        except (EOFError, KeyboardInterrupt):
            say()
            return 0
        if choice not in options:
            say(" Unknown choice.")
            continue
        code = options[choice][1]()
        if choice == "6":
            return code
        say(f"\n Finished with exit code {code}.")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Check, install, configure and run the project.")
    parser.add_argument("--setup", action="store_true", help="install/configure only, then stop")
    parser.add_argument("--setup-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--demo", action="store_true", help="run one live ITS fit")
    parser.add_argument("--verify", action="store_true", help="run the saved-result tests")
    parser.add_argument("--summary", action="store_true", help="print the reviewer summary")
    parser.add_argument("--serve", action="store_true", help="serve docs/ locally")
    parser.add_argument("--env", action="store_true", help="print the resolved environment")
    parser.add_argument("--port", type=int, default=8766, help="port for --serve (default 8766)")
    args = parser.parse_args(argv)

    if not inside_project_venv():
        return ensure_venv()

    python = Path(sys.executable)
    if setup(python) != 0:
        return 1
    if args.setup or args.setup_only:
        say("[setup] Environment is ready.")
        return 0

    if args.demo:
        return run_script(python, str(ROOT / "demo_its.py"))
    if args.verify:
        return run_script(python, "-m", "unittest", "tests.test_saved_results")
    if args.summary:
        return run_script(python, str(ROOT / "src/project_summary.py"))
    if args.env:
        return environment_report(python)
    if args.serve:
        return serve_site(python, args.port)
    return menu(python)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
