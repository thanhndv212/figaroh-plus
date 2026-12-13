"""Q2.5 (#269): shims removed in 2.0 warn in 1.3."""

import re
import subprocess
import sys
from pathlib import Path

import pytest

import figaroh.identification as ident
from figaroh.identification import reconstruction

SRC = Path(reconstruction.__file__).resolve().parents[2]


def _run(code):
    # A fresh interpreter: the import-time warning fires only on the first
    # import in a process, and other tests may already have imported it.
    return subprocess.run(
        [sys.executable, "-W", "always::DeprecationWarning", "-c", code, str(SRC)],
        capture_output=True,
        text=True,
    )


def test_physical_comparator_import_warns_and_still_aliases():
    done = _run(
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "import figaroh.identification._physical_comparator as sh; "
        "import figaroh.identification.physical_fit as pf; "
        "assert sh is pf"
    )
    assert done.returncode == 0, done.stderr
    # Attributed to the importing code, not to importlib or the shim itself.
    # (Third-party imports add their own DeprecationWarnings to stderr.)
    assert re.search(
        r"^<string>:1: DeprecationWarning: .*_physical_comparator.*"
        r"figaroh\.identification\.physical_fit",
        done.stderr,
        re.MULTILINE,
    ), done.stderr


def test_importing_the_package_does_not_warn():
    done = _run(
        "import sys, warnings; sys.path.insert(0, sys.argv[1]); "
        # Only this library's shim messages: dependencies emit their own.
        "warnings.filterwarnings('error', message='.*(_physical_comparator|"
        "run_option_a_reconstruction).*'); "
        "import figaroh.identification, figaroh.identification.physical_fit, "
        "figaroh.identification.reconstruction"
    )
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize("owner", [reconstruction, ident])
def test_run_option_a_reconstruction_warns_and_delegates(owner, monkeypatch):
    calls = []

    def fake(*args, **kwargs):
        calls.append((args, kwargs))
        return "result"

    monkeypatch.setattr(reconstruction, "run_reconstruction", fake)
    with pytest.warns(DeprecationWarning, match="run_reconstruction") as caught:
        out = owner.run_option_a_reconstruction(1, 2, max_iters=3)
    assert out == "result"
    assert calls == [((1, 2), {"max_iters": 3})]
    assert caught[0].filename == __file__
