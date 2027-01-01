"""Helpers of ``figaroh.utils.error_handling``, deprecated in 1.7 (#373).

They keep working, and stay tested, until their removal in 2.0.
"""

import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import figaroh
from figaroh.utils import error_handling as eh
from figaroh.utils.results_manager import ResultsManager

SRC = Path(figaroh.__file__).resolve().parent


@eh.handle_identification_errors
def _failing_identification():
    raise ValueError("no data")


def _context():
    return eh.ErrorContext("operation")


CALLS = {
    "validate_robot_config": lambda: eh.validate_robot_config({"robot_name": "r"}),
    "validate_trajectory_data": lambda: eh.validate_trajectory_data(np.ones((3, 2))),
    "validate_numeric_range": lambda: eh.validate_numeric_range(1.0, 0.0, 2.0),
    "validate_robot_initialization": lambda: eh.validate_robot_initialization(len),
    "validate_input_data": lambda: eh.validate_input_data(len),
    "safe_execute": lambda: eh.safe_execute(len, []),
    "setup_example_logging": lambda: eh.setup_example_logging(),
    "ErrorContext": _context,
}


@pytest.mark.parametrize("name", CALLS)
def test_helper_warns_and_names_the_caller(name):
    with pytest.warns(
        DeprecationWarning, match=f"^{name} is deprecated in 1.7.*2.0; "
    ) as caught:
        CALLS[name]()
    assert len(caught) == 1
    assert caught[0].filename == __file__


def test_kept_names_and_results_manager_do_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        ResultsManager("calibration", "robot")
        eh.handle_calibration_errors(len)
        with pytest.raises(eh.IdentificationError, match="no data"):
            _failing_identification()


def test_importing_the_helpers_does_not_warn():
    code = (
        "import sys, warnings; sys.path.insert(0, sys.argv[1]); "
        "warnings.filterwarnings('error', message='.*deprecated in 1.7.*'); "
        "from figaroh.utils import *; from figaroh.utils.error_handling import *"
    )
    done = subprocess.run(
        [sys.executable, "-c", code, str(SRC.parent)], capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr


@pytest.mark.filterwarnings("ignore:.*deprecated in 1.7:DeprecationWarning")
class TestBehaviourUntilRemoval:
    @pytest.mark.parametrize("config", ["not a dict", {"other": 1}])
    def test_robot_config(self, config):
        with pytest.raises(eh.ValidationError):
            eh.validate_robot_config(config)

    @pytest.mark.parametrize("bad", [np.nan, np.inf])
    def test_trajectory_values(self, bad):
        qd = np.ones((5, 2))
        qd[2, 1] = bad
        with pytest.raises(eh.ValidationError):
            eh.validate_trajectory_data(np.ones((5, 2)), qd)

    def test_trajectory_shape(self):
        with pytest.raises(eh.ValidationError, match="shape"):
            eh.validate_trajectory_data(np.ones((5, 2)), np.ones((4, 2)))

    @pytest.mark.parametrize("value", [-1.0, 11.0, np.array([1.0, -1.0])])
    def test_numeric_range(self, value):
        with pytest.raises(eh.ValidationError):
            eh.validate_numeric_range(value, 0.0, 10.0)

    def test_input_data(self):
        double = eh.validate_input_data(lambda data: data * 2)
        np.testing.assert_array_equal(double(np.array([1.0, 2.0])), [2.0, 4.0])
        with pytest.raises(eh.ValidationError):
            double(np.array([1.0, np.nan]))

    def test_robot_initialization(self):
        with pytest.raises(eh.RobotInitializationError):
            eh.validate_robot_initialization(int)("x")

    def test_safe_execute(self):
        assert eh.safe_execute(max, 2, 3) == (True, 3)
        ok, error = eh.safe_execute(int, "x")
        assert not ok and isinstance(error, ValueError)

    def test_error_context(self):
        with pytest.raises(ValueError):
            with eh.ErrorContext("operation"):
                raise ValueError("x")
        with eh.ErrorContext("operation", raise_on_error=False) as context:
            raise ValueError("x")
        assert isinstance(context.error, ValueError)
