# Copyright [2021-2027] Thanh Nguyen

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

# http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Typed result of a calibration or an identification, and its JSON file.

``calibrator.estimation_result()`` and ``identification.estimation_result()``
return an :class:`EstimationResult` after ``solve()``. :func:`write_result`
and :func:`read_result` convert it to and from ``result.json``. The contract is
docs/decisions/result-file-and-script-api.md (#302).
"""

from .file import read_result, result_schema, write_result
from .result import (
    SCHEMA_VERSION,
    Covariance,
    EstimationResult,
    FrameEstimate,
    HeldParameter,
    InvalidResultError,
    Method,
    Metric,
    ModelIdentity,
    ParameterCombination,
    ParameterEstimate,
    Redundancy,
    ResultError,
    RunIdentity,
)

__all__ = [
    "SCHEMA_VERSION",
    "Covariance",
    "EstimationResult",
    "FrameEstimate",
    "HeldParameter",
    "InvalidResultError",
    "Method",
    "Metric",
    "ModelIdentity",
    "ParameterCombination",
    "ParameterEstimate",
    "Redundancy",
    "ResultError",
    "RunIdentity",
    "read_result",
    "result_schema",
    "write_result",
]
