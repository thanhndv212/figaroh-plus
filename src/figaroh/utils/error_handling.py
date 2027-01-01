"""
Exceptions raised by FIGAROH and the decorators that raise them.

The validation, logging and execution helpers below are deprecated in 1.7 and
will be removed in 2.0.
"""

import functools
import logging
import warnings
from typing import Any, Callable, Dict, Optional, TypeVar, Union
import numpy as np

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

# Type variable for decorators
F = TypeVar("F", bound=Callable[..., Any])


# Custom Exception Classes
# FigarohExampleError is resolved by the module __getattr__ below.
__all__ = [  # noqa: F822
    "FigarohError",
    "FigarohExampleError",
    "RobotInitializationError",
    "ConfigurationError",
    "DataProcessingError",
    "CalibrationError",
    "IdentificationError",
    "ValidationError",
    "validate_robot_config",
    "validate_trajectory_data",
    "validate_numeric_range",
    "validate_robot_initialization",
    "validate_input_data",
    "handle_calibration_errors",
    "handle_identification_errors",
    "safe_execute",
    "setup_example_logging",
    "ErrorContext",
]


class FigarohError(Exception):
    """Base exception for the errors FIGAROH raises itself."""

    pass


class RobotInitializationError(FigarohError):
    """Exception raised when robot initialization fails."""

    pass


class ConfigurationError(FigarohError):
    """Exception raised for configuration-related issues."""

    pass


class DataProcessingError(FigarohError):
    """Exception raised during data processing operations."""

    pass


class CalibrationError(FigarohError):
    """Exception raised during calibration procedures."""

    pass


class IdentificationError(FigarohError):
    """Exception raised during identification procedures."""

    pass


class ValidationError(FigarohError):
    """Exception raised when validation fails."""

    pass


def _warn_deprecated(name: str, advice: str) -> None:
    # stacklevel 3: this helper, the deprecated name, then its caller.
    warnings.warn(
        f"{name} is deprecated in 1.7, will be removed in 2.0; {advice}",
        DeprecationWarning,
        stacklevel=3,
    )


# Validation Functions
def validate_robot_config(config: Dict[str, Any]) -> None:
    """
    Validate robot configuration dictionary.

    .. deprecated:: 1.7
        Check the configuration in your own code. Removal in 2.0.

    Args:
        config: Configuration dictionary to validate

    Raises:
        ValidationError: If configuration is invalid
    """
    _warn_deprecated(
        "validate_robot_config", "check the configuration in your own code"
    )
    if not isinstance(config, dict):
        raise ValidationError("Configuration must be a dictionary")

    # Check for required fields
    required_fields = ["robot_name"]
    missing_fields = [field for field in required_fields if field not in config]

    if missing_fields:
        raise ValidationError(f"Missing required fields: {missing_fields}")


def validate_trajectory_data(
    q: np.ndarray,
    qd: Optional[np.ndarray] = None,
    qdd: Optional[np.ndarray] = None,
    tau: Optional[np.ndarray] = None,
) -> None:
    """
    Validate trajectory data arrays.

    .. deprecated:: 1.7
        Check the array shapes and values in your own code. Removal in 2.0.

    Args:
        q: Joint positions
        qd: Joint velocities (optional)
        qdd: Joint accelerations (optional)
        tau: Joint torques (optional)

    Raises:
        ValidationError: If data is invalid
    """
    _warn_deprecated(
        "validate_trajectory_data", "check the array shapes and values in your own code"
    )
    if not isinstance(q, np.ndarray):
        raise ValidationError("Joint positions must be numpy array")

    if q.ndim != 2:
        raise ValidationError("Joint positions must be 2D array (n_samples, n_joints)")

    n_samples, n_joints = q.shape

    # Validate other arrays if provided
    arrays_to_check = [("velocities", qd), ("accelerations", qdd), ("torques", tau)]

    for name, array in arrays_to_check:
        if array is not None:
            if not isinstance(array, np.ndarray):
                raise ValidationError(f"{name} must be numpy array")

            if array.shape != (n_samples, n_joints):
                raise ValidationError(
                    f"{name} shape {array.shape} doesn't match "
                    f"positions shape {(n_samples, n_joints)}"
                )

            if np.any(np.isnan(array)):
                raise ValidationError(f"{name} contains NaN values")

            if np.any(np.isinf(array)):
                raise ValidationError(f"{name} contains infinite values")


def validate_numeric_range(
    value: Union[float, int, np.ndarray],
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
    name: str = "value",
) -> None:
    """
    Validate that numeric value(s) are within specified range.

    .. deprecated:: 1.7
        Compare the values directly. Removal in 2.0.

    Args:
        value: Value or array to validate
        min_val: Minimum allowed value
        max_val: Maximum allowed value
        name: Name of the value for error messages

    Raises:
        ValidationError: If value is out of range
    """
    _warn_deprecated("validate_numeric_range", "compare the values directly")
    if isinstance(value, np.ndarray):
        if min_val is not None and np.any(value < min_val):
            raise ValidationError(f"{name} contains values below {min_val}")

        if max_val is not None and np.any(value > max_val):
            raise ValidationError(f"{name} contains values above {max_val}")
    else:
        if min_val is not None and value < min_val:
            raise ValidationError(f"{name} {value} is below minimum {min_val}")

        if max_val is not None and value > max_val:
            raise ValidationError(f"{name} {value} is above maximum {max_val}")


# Decorator Functions
def validate_robot_initialization(func: F) -> F:
    """
    Decorator to validate robot initialization.

    .. deprecated:: 1.7
        Catch the exception and raise RobotInitializationError. Removal in 2.0.

    Args:
        func: Function to decorate

    Returns:
        Decorated function with robot validation
    """
    _warn_deprecated(
        "validate_robot_initialization",
        "catch the exception and raise RobotInitializationError",
    )

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            raise RobotInitializationError(f"Robot initialization failed: {e}") from e

    return wrapper


def validate_input_data(func: F) -> F:
    """
    Decorator to validate input data for processing functions.

    .. deprecated:: 1.7
        Check the arrays with numpy.isfinite. Removal in 2.0.

    Args:
        func: Function to decorate

    Returns:
        Decorated function with input validation
    """
    _warn_deprecated("validate_input_data", "check the arrays with numpy.isfinite")

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        try:
            # Basic validation - can be extended based on function signature
            for arg in args:
                if isinstance(arg, np.ndarray):
                    if np.any(np.isnan(arg)):
                        raise ValidationError("Input data contains NaN values")
                    if np.any(np.isinf(arg)):
                        raise ValidationError("Input data contains infinite values")

            return func(*args, **kwargs)
        except ValidationError:
            raise
        except Exception as e:
            raise DataProcessingError(f"Data processing failed: {e}") from e

    return wrapper


def handle_calibration_errors(func: F) -> F:
    """
    Decorator to handle calibration-specific errors.

    Args:
        func: Function to decorate

    Returns:
        Decorated function with calibration error handling
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except (ValueError, np.linalg.LinAlgError) as e:
            raise CalibrationError(f"Calibration failed: {e}") from e
        except Exception as e:
            logger.error(f"Unexpected error in calibration: {e}")
            raise CalibrationError(f"Unexpected calibration error: {e}") from e

    return wrapper


def handle_identification_errors(func: F) -> F:
    """
    Decorator to handle identification-specific errors.

    Args:
        func: Function to decorate

    Returns:
        Decorated function with identification error handling
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except (ValueError, np.linalg.LinAlgError) as e:
            raise IdentificationError(f"Identification failed: {e}") from e
        except Exception as e:
            logger.error(f"Unexpected error in identification: {e}")
            raise IdentificationError(f"Unexpected identification error: {e}") from e

    return wrapper


def safe_execute(func: F, *args, **kwargs) -> tuple:
    """
    Safely execute a function and return (success, result_or_error).

    .. deprecated:: 1.7
        Use try/except. Removal in 2.0.

    Args:
        func: Function to execute
        *args: Positional arguments for the function
        **kwargs: Keyword arguments for the function

    Returns:
        Tuple of (success_flag, result_or_exception)
    """
    _warn_deprecated("safe_execute", "use try/except")
    try:
        result = func(*args, **kwargs)
        return True, result
    except Exception as e:
        logger.error(f"Function {func.__name__} failed: {e}")
        return False, e


# Logging Utilities
def setup_example_logging(
    log_level: str = "INFO", log_file: Optional[str] = None
) -> logging.Logger:
    """
    Setup logging for FIGAROH examples.

    .. deprecated:: 1.7
        Configure the logging module in your script. Removal in 2.0.

    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        log_file: Optional log file path

    Returns:
        Configured logger instance
    """
    _warn_deprecated(
        "setup_example_logging", "configure the logging module in your script"
    )
    return _example_logger(log_level, log_file)


def _example_logger(
    log_level: str = "INFO", log_file: Optional[str] = None
) -> logging.Logger:
    """Return the "figaroh_examples" logger with fresh handlers.

    Used by ``ResultsManager``, which prints its messages through it.
    """
    logger = logging.getLogger("figaroh_examples")
    logger.setLevel(getattr(logging, log_level.upper()))

    # Remove existing handlers
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)

    # Create formatter
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler if specified
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


# Context Managers
class ErrorContext:
    """Context manager for structured error handling.

    .. deprecated:: 1.7
        Use try/except. Removal in 2.0.
    """

    def __init__(self, operation_name: str, raise_on_error: bool = True):
        _warn_deprecated("ErrorContext", "use try/except")
        self.operation_name = operation_name
        self.raise_on_error = raise_on_error
        self.error = None

    def __enter__(self):
        logger.info(f"Starting {self.operation_name}")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is not None:
            error_msg = f"{self.operation_name} failed: {exc_val}"
            logger.error(error_msg)
            self.error = exc_val

            if self.raise_on_error:
                return False  # Re-raise the exception
            else:
                return True  # Suppress the exception
        else:
            logger.info(f"{self.operation_name} completed successfully")
            return True


def _deprecated_base_error(stacklevel):
    # stacklevel counts from the caller of this helper, so the warning
    # points at the code that still uses the old name.
    warnings.warn(
        "FigarohExampleError is deprecated and will be removed in 2.0; "
        "use FigarohError.",
        DeprecationWarning,
        stacklevel=stacklevel + 1,
    )
    return FigarohError


def __getattr__(name):
    # Deprecated alias, removed in 2.0. Resolved lazily so that only code
    # that still uses the old name sees the warning.
    if name == "FigarohExampleError":
        return _deprecated_base_error(stacklevel=2)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
