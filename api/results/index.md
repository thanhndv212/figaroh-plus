# Results

One result type for calibration and identification, and its file `result.json` (#302). The names are [experimental](https://thanhndv212.github.io/figaroh-plus/api/stability/#experimental-areas); the meaning of the file for a given `schema_version` is not. The reasons for the design are in the [decision record](https://github.com/thanhndv212/figaroh-plus/blob/devel/docs/decisions/result-file-and-script-api.md).

```
from figaroh.results import read_result, write_result

calibrator.solve()
result = calibrator.estimation_result(user_metadata={"operator": "lab 2"})
write_result(result, "result.json")

result = read_result("result.json")
offset = result.parameter("offsetRZ_arm_1_joint")
print(offset.estimate, offset.std, offset.unit)
```

`archive_run()` writes `result.json` next to the other files of a run.

## How to read it

- **Failed or rejected runs have no estimated values.** `read_result()` raises `InvalidResultError` for their files. With `allow_invalid=True` it returns the reasons and metrics.
- **A missing number is `null`** and the matching `*_reason` says why.
- **`estimate` is the complete value**, not a correction to add to `nominal`. A geometric error has the nominal value 0, so its estimate is the error.
- **`std` is an absolute standard deviation** in the unit of the parameter. Existing keys such as `std dev of estimated param` are percentages.
- **A frame is the pose of `child` in `parent`**: a point `p` in `child` is `R p + xyz` in `parent`. The parent `measurement` is the frame in which the measured poses are given. For a camera calibration, the poses are given in the frame named by `method.settings.measured_in`.
- **Dependent parameters** are described in `redundancy`. A base parameter is the sum of its terms, and `held` names the parameters that were not fitted.

## Parameters of your own

FIGAROH does not guess units. A custom identification parameter needs a `unit` in its configuration:

```
custom_parameters:
  drag:
    values: [0.0]
    per_joint: true
    unit: N·m·s²/rad²
```

A subclass that adds other parameters describes them:

```
class TableCalibration(BaseCalibration):
    def result_parameters(self):
        return {"table_height": {"unit": "m", "description": "Height of the table."}}
```

Without this, `solve()` still works, `estimation_result()` raises an error that names the parameter, and `archive_run()` raises a `UserWarning` and writes no `result.json`. The archive keeps the reason: `no_result_file` in the run's entry of `index.jsonl`, `null` when the file was written.

## Types and functions

## `figaroh.results.result`

The types of an estimation result (#302).

They hold plain Python values only and do not depend on a solver. A number that does not exist is `None` and the matching `*_reason` says why; the constructors refuse one without the other.

### `ResultError`

Bases: `ValueError`

A result cannot be built, written or read.

### `InvalidResultError`

Bases: `ResultError`

The file is of a failed run or a rejected estimate: it has no values.

### `ParameterEstimate(name, kind, description, unit, state, joint=None, body=None, nominal=None, nominal_reason=None, estimate=None, estimate_reason=None, std=None, std_reason=None)`

One parameter: what it means, and its value before and after the run.

`estimate` is the complete value, not a correction to add to `nominal`. `std` is the absolute standard deviation in `unit`. `state` is `estimated`, or `fixed` for a value the run did not determine.

### `Covariance(kind, names, matrix)`

Covariance of the estimated parameters, in the order of `names`.

The entry of two parameters has the product of their units. `kind` is `least_squares`, `weighted_least_squares` or `posterior` (includes the priors).

### `FrameEstimate(role, parent, child, state, xyz=None, quaternion_xyzw=None, reason=None, parameters=(), held=(), marker=None, session=None)`

Pose of `child` in `parent`.

A point `p` given in `child` is `R p + xyz` in `parent`. `R` is the rotation of the unit quaternion `quaternion_xyzw`; `xyz` is in metres. `role` is `base`, `tool` or `camera`. `state` is `estimated`, `partly_estimated` (`held` names the components that stayed at 0) or `fixed` (a frame that was given as known). `parameters` names the fitted parameters behind the pose.

### `ParameterCombination(name, terms)`

What a fitted value stands for: the sum of `coefficient * parameter`.

`terms` holds `(name, coefficient)`. A coefficient has the unit of the combination divided by the unit of its parameter.

### `HeldParameter(name, reason)`

A candidate parameter that was not fitted, and why.

### `Redundancy(combinations=(), held=())`

What the values stand for when the data cannot separate parameters.

### `Method(name, stage, settings=dict())`

Estimator, the stage whose values are reported, and the settings that change what the values mean.

### `ModelIdentity(name, urdf_sha256=None, urdf_sha256_reason=None)`

The nominal model: its name and the SHA-256 of its URDF file.

### `Metric(name, unit, value=None, value_reason=None)`

A quality figure, named `<stage>.<metric>`.

### `RunIdentity(run_id, started, finished, figaroh_version, data=dict())`

When and with what the result was computed.

`data` maps the configuration key of each input file to its SHA-256, or to `None` when the file could not be read.

### `EstimationResult(task, status, method, model, run, status_reason='', parameters=(), covariance=None, covariance_reason=None, frames=(), redundancy=Redundancy(), quality=(), stages=(), user_metadata=dict(), schema_version=SCHEMA_VERSION)`

The outcome of one calibration or identification run.

`status` is `ok`, `failed` (the solver did not converge) or `rejected` (the requested estimate did not meet its conditions). Only an `ok` result has estimated values, a covariance and fitted frames.

#### `parameter(name)`

The parameter called `name`.

Raises:

| Type       | Description    |
| ---------- | -------------- |
| `KeyError` | there is none. |

Source code in `src/figaroh/results/result.py`

```
def parameter(self, name: str) -> ParameterEstimate:
    """The parameter called ``name``.

    Raises:
        KeyError: there is none.
    """
    for p in self.parameters:
        if p.name == name:
            return p
    raise KeyError(name)
```

### `json_copy(value, where='user_metadata')`

Deep copy of `value`.

Raises:

| Type          | Description                                                                                                                          |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| `ResultError` | a part of it is not a JSON type, and would come back changed from a file (a tuple, a NumPy number, NaN, a key that is not a string). |

Source code in `src/figaroh/results/result.py`

```
def json_copy(value, where="user_metadata"):
    """Deep copy of ``value``.

    Raises:
        ResultError: a part of it is not a JSON type, and would come back
            changed from a file (a tuple, a NumPy number, NaN, a key that is
            not a string).
    """
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if type(value) is list:
        return [json_copy(v, f"{where}[{i}]") for i, v in enumerate(value)]
    if type(value) is dict:
        for key in value:
            if type(key) is not str:
                raise ResultError(f"{where}: the key {key!r} is not a string")
        return {k: json_copy(v, f"{where}.{k}") for k, v in value.items()}
    raise ResultError(
        f"{where} is {value!r} ({type(value).__name__}); only None, bool, int, "
        "finite float, str, list and dict can be stored in JSON unchanged"
    )
```

## `figaroh.results.file`

Write and read an estimation result as strict JSON (#302).

The JSON Schema `result.schema.json` next to this module describes the file.

### `result_schema()`

The JSON Schema (draft 2020-12) of the file.

Source code in `src/figaroh/results/file.py`

```
def result_schema() -> Dict[str, Any]:
    """The JSON Schema (draft 2020-12) of the file."""
    path = resources.files("figaroh.results") / "result.schema.json"
    return json.loads(path.read_text(encoding="utf-8"))
```

### `write_result(result, path)`

Write `result` to `path` as JSON.

The file is replaced only once it is complete.

Returns:

| Type  | Description       |
| ----- | ----------------- |
| `str` | path as a string. |

Raises:

| Type          | Description                                                                                             |
| ------------- | ------------------------------------------------------------------------------------------------------- |
| `ResultError` | the metadata, method settings or stage metrics of the result contain something that is not a JSON type. |

Source code in `src/figaroh/results/file.py`

```
def write_result(result: EstimationResult, path) -> str:
    """Write ``result`` to ``path`` as JSON.

    The file is replaced only once it is complete.

    Returns:
        ``path`` as a string.

    Raises:
        ResultError: the metadata, method settings or stage metrics of the
            result contain something that is not a JSON type.
    """
    data = asdict(result)
    json_copy(data["user_metadata"])
    json_copy(data["method"]["settings"], "method.settings")
    json_copy([s["metrics"] for s in data["stages"]], "stage metrics")
    text = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)
    path = os.fspath(path)
    partial = f"{path}.part"
    with open(partial, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    os.replace(partial, path)
    return path
```

### `read_result(path, allow_invalid=False)`

Read a file of :func:`write_result`.

Parameters:

| Name            | Type   | Description                                                                                              | Default    |
| --------------- | ------ | -------------------------------------------------------------------------------------------------------- | ---------- |
| `path`          |        | the file                                                                                                 | *required* |
| `allow_invalid` | `bool` | return the result of a failed run or a rejected estimate too. It has reasons and metrics, but no values. | `False`    |

Raises:

| Type                 | Description                                                                                |
| -------------------- | ------------------------------------------------------------------------------------------ |
| `InvalidResultError` | the status is not ok and allow_invalid is False.                                           |
| `ResultError`        | the file is not a FIGAROH result, or a newer FIGAROH wrote it with a later schema version. |

Source code in `src/figaroh/results/file.py`

```
def read_result(path, allow_invalid: bool = False) -> EstimationResult:
    """Read a file of :func:`write_result`.

    Args:
        path: the file
        allow_invalid: return the result of a failed run or a rejected
            estimate too. It has reasons and metrics, but no values.

    Raises:
        InvalidResultError: the status is not ``ok`` and ``allow_invalid`` is
            False.
        ResultError: the file is not a FIGAROH result, or a newer FIGAROH
            wrote it with a later schema version.
    """
    with open(path, encoding="utf-8") as f:
        try:
            data = json.load(f, parse_constant=_not_json)
        except ValueError as e:
            raise ResultError(f"{path} is not a FIGAROH result file: {e}") from e
    version = data.get("schema_version") if isinstance(data, dict) else None
    if type(version) is not int or version < 1:
        raise ResultError(f"{path} is not a FIGAROH result file: no schema_version")
    if version > SCHEMA_VERSION:
        raise ResultError(
            f"{path} has schema version {version}; this FIGAROH reads up to "
            f"{SCHEMA_VERSION}. Update FIGAROH."
        )
    result = _build(EstimationResult, data, "result")
    if not result.valid and not allow_invalid:
        raise InvalidResultError(
            f"{path} is the result of a {result.status} run "
            f"({result.status_reason or 'no reason given'}) and has no values. "
            "Use allow_invalid=True to read its reasons and metrics."
        )
    return result
```

## JSON Schema

`figaroh.results.result_schema()` returns this schema.

```
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "FIGAROH estimation result",
  "description": "Outcome of one calibration or identification run. A value that does not exist is null and the matching *_reason says why. Readers ignore keys they do not know.",
  "type": "object",
  "required": [
    "schema_version",
    "task",
    "status",
    "status_reason",
    "method",
    "model",
    "run",
    "parameters",
    "covariance",
    "covariance_reason",
    "frames",
    "redundancy",
    "quality",
    "stages",
    "user_metadata"
  ],
  "properties": {
    "schema_version": {
      "const": 1
    },
    "task": {
      "enum": [
        "calibration",
        "identification"
      ],
      "description": "What was estimated."
    },
    "status": {
      "enum": [
        "ok",
        "failed",
        "rejected"
      ],
      "description": "failed: the solver did not converge. rejected: the requested estimate did not meet its conditions. Only ok has estimated values."
    },
    "status_reason": {
      "type": "string",
      "description": "Why the status is not ok; empty otherwise."
    },
    "method": {
      "$ref": "#/$defs/method"
    },
    "model": {
      "$ref": "#/$defs/model"
    },
    "run": {
      "$ref": "#/$defs/run"
    },
    "parameters": {
      "type": "array",
      "items": {
        "$ref": "#/$defs/parameter"
      }
    },
    "covariance": {
      "oneOf": [
        {
          "type": "null"
        },
        {
          "$ref": "#/$defs/covariance"
        }
      ]
    },
    "covariance_reason": {
      "type": [
        "string",
        "null"
      ],
      "description": "Why there is no covariance."
    },
    "frames": {
      "type": "array",
      "items": {
        "$ref": "#/$defs/frame"
      }
    },
    "redundancy": {
      "$ref": "#/$defs/redundancy"
    },
    "quality": {
      "type": "array",
      "items": {
        "$ref": "#/$defs/metric"
      },
      "description": "Metrics named <stage>.<metric>."
    },
    "stages": {
      "type": "array",
      "items": {
        "$ref": "#/$defs/stage"
      }
    },
    "user_metadata": {
      "type": "object",
      "description": "Data of the user, stored unchanged."
    }
  },
  "allOf": [
    {
      "oneOf": [
        {
          "properties": {
            "covariance": {
              "type": "null"
            },
            "covariance_reason": {
              "type": "string",
              "minLength": 1
            }
          },
          "required": [
            "covariance_reason"
          ]
        },
        {
          "properties": {
            "covariance": {
              "not": {
                "type": "null"
              }
            },
            "covariance_reason": {
              "type": "null"
            }
          }
        }
      ]
    },
    {
      "if": {
        "properties": {
          "status": {
            "enum": [
              "failed",
              "rejected"
            ]
          }
        }
      },
      "then": {
        "properties": {
          "status_reason": {
            "minLength": 1
          },
          "covariance": {
            "type": "null"
          },
          "parameters": {
            "items": {
              "if": {
                "properties": {
                  "state": {
                    "const": "estimated"
                  }
                }
              },
              "then": {
                "properties": {
                  "estimate": {
                    "type": "null"
                  },
                  "std": {
                    "type": "null"
                  }
                }
              }
            }
          },
          "frames": {
            "items": {
              "if": {
                "properties": {
                  "state": {
                    "not": {
                      "const": "fixed"
                    }
                  }
                }
              },
              "then": {
                "properties": {
                  "xyz": {
                    "type": "null"
                  },
                  "quaternion_xyzw": {
                    "type": "null"
                  }
                }
              }
            }
          }
        }
      }
    }
  ],
  "$defs": {
    "method": {
      "type": "object",
      "required": [
        "name",
        "stage",
        "settings"
      ],
      "properties": {
        "name": {
          "type": "string",
          "description": "Estimator."
        },
        "stage": {
          "type": "string",
          "description": "The stage whose values are reported."
        },
        "settings": {
          "type": "object",
          "description": "Settings that change what the values mean."
        }
      }
    },
    "model": {
      "type": "object",
      "required": [
        "name",
        "urdf_sha256"
      ],
      "properties": {
        "name": {
          "type": "string",
          "description": "Name of the nominal model."
        },
        "urdf_sha256": {
          "type": [
            "string",
            "null"
          ],
          "description": "SHA-256 of its URDF file."
        },
        "urdf_sha256_reason": {
          "type": [
            "string",
            "null"
          ]
        }
      },
      "allOf": [
        {
          "oneOf": [
            {
              "properties": {
                "urdf_sha256": {
                  "type": "null"
                },
                "urdf_sha256_reason": {
                  "type": "string",
                  "minLength": 1
                }
              },
              "required": [
                "urdf_sha256_reason"
              ]
            },
            {
              "properties": {
                "urdf_sha256": {
                  "not": {
                    "type": "null"
                  }
                },
                "urdf_sha256_reason": {
                  "type": "null"
                }
              }
            }
          ]
        }
      ]
    },
    "run": {
      "type": "object",
      "required": [
        "run_id",
        "started",
        "finished",
        "figaroh_version",
        "data"
      ],
      "properties": {
        "run_id": {
          "type": "string"
        },
        "started": {
          "type": "string",
          "description": "ISO 8601, UTC."
        },
        "finished": {
          "type": "string",
          "description": "ISO 8601, UTC."
        },
        "figaroh_version": {
          "type": "string"
        },
        "data": {
          "type": "object",
          "description": "SHA-256 of each input file by its configuration key.",
          "additionalProperties": {
            "type": [
              "string",
              "null"
            ]
          }
        }
      }
    },
    "parameter": {
      "type": "object",
      "required": [
        "name",
        "kind",
        "description",
        "unit",
        "state",
        "nominal",
        "estimate",
        "std"
      ],
      "properties": {
        "name": {
          "type": "string"
        },
        "kind": {
          "type": "string",
          "description": "joint_placement, joint_offset, compliance, loop_frame, base_frame, camera_frame, tool_frame, mass, first_moment, inertia, viscous_friction, coulomb_friction, actuator_inertia, effort_offset, base_parameter, custom, or one of a workflow."
        },
        "description": {
          "type": "string"
        },
        "unit": {
          "type": "string",
          "minLength": 1,
          "description": "SI unit; 1 if dimensionless."
        },
        "state": {
          "enum": [
            "estimated",
            "fixed"
          ],
          "description": "fixed: the run did not determine it."
        },
        "joint": {
          "type": [
            "string",
            "null"
          ],
          "description": "Joint it belongs to."
        },
        "body": {
          "type": [
            "string",
            "null"
          ],
          "description": "Body or frame it belongs to."
        },
        "nominal": {
          "type": [
            "number",
            "null"
          ],
          "description": "Value before the run."
        },
        "nominal_reason": {
          "type": [
            "string",
            "null"
          ]
        },
        "estimate": {
          "type": [
            "number",
            "null"
          ],
          "description": "Complete value after the run, not a correction to nominal."
        },
        "estimate_reason": {
          "type": [
            "string",
            "null"
          ]
        },
        "std": {
          "type": [
            "number",
            "null"
          ],
          "description": "Standard deviation, in unit."
        },
        "std_reason": {
          "type": [
            "string",
            "null"
          ]
        }
      },
      "allOf": [
        {
          "oneOf": [
            {
              "properties": {
                "nominal": {
                  "type": "null"
                },
                "nominal_reason": {
                  "type": "string",
                  "minLength": 1
                }
              },
              "required": [
                "nominal_reason"
              ]
            },
            {
              "properties": {
                "nominal": {
                  "not": {
                    "type": "null"
                  }
                },
                "nominal_reason": {
                  "type": "null"
                }
              }
            }
          ]
        },
        {
          "oneOf": [
            {
              "properties": {
                "estimate": {
                  "type": "null"
                },
                "estimate_reason": {
                  "type": "string",
                  "minLength": 1
                }
              },
              "required": [
                "estimate_reason"
              ]
            },
            {
              "properties": {
                "estimate": {
                  "not": {
                    "type": "null"
                  }
                },
                "estimate_reason": {
                  "type": "null"
                }
              }
            }
          ]
        },
        {
          "oneOf": [
            {
              "properties": {
                "std": {
                  "type": "null"
                },
                "std_reason": {
                  "type": "string",
                  "minLength": 1
                }
              },
              "required": [
                "std_reason"
              ]
            },
            {
              "properties": {
                "std": {
                  "not": {
                    "type": "null"
                  }
                },
                "std_reason": {
                  "type": "null"
                }
              }
            }
          ]
        }
      ]
    },
    "covariance": {
      "type": "object",
      "required": [
        "kind",
        "names",
        "matrix"
      ],
      "properties": {
        "kind": {
          "enum": [
            "least_squares",
            "weighted_least_squares",
            "posterior"
          ],
          "description": "posterior includes the priors."
        },
        "names": {
          "type": "array",
          "items": {
            "type": "string"
          },
          "description": "Order of the rows and columns."
        },
        "matrix": {
          "type": "array",
          "items": {
            "type": "array",
            "items": {
              "type": "number"
            }
          },
          "description": "An entry has the product of the units of its two parameters."
        }
      }
    },
    "frame": {
      "type": "object",
      "required": [
        "role",
        "parent",
        "child",
        "state",
        "xyz",
        "quaternion_xyzw"
      ],
      "properties": {
        "role": {
          "enum": [
            "base",
            "tool",
            "camera"
          ],
          "description": "What the frame is."
        },
        "parent": {
          "type": "string"
        },
        "child": {
          "type": "string"
        },
        "state": {
          "enum": [
            "estimated",
            "partly_estimated",
            "fixed"
          ],
          "description": "partly_estimated: the components in held stayed at 0."
        },
        "xyz": {
          "type": [
            "array",
            "null"
          ],
          "items": {
            "type": "number"
          },
          "minItems": 3,
          "maxItems": 3,
          "description": "Origin of child in parent, m."
        },
        "quaternion_xyzw": {
          "type": [
            "array",
            "null"
          ],
          "items": {
            "type": "number"
          },
          "minItems": 4,
          "maxItems": 4,
          "description": "Rotation R of child in parent: p_parent = R p_child + xyz."
        },
        "reason": {
          "type": [
            "string",
            "null"
          ],
          "description": "Why there is no pose."
        },
        "parameters": {
          "type": "array",
          "items": {
            "type": "string"
          },
          "description": "Fitted parameters behind the pose."
        },
        "held": {
          "type": "array",
          "items": {
            "type": "string"
          },
          "description": "Components that stayed at 0."
        },
        "marker": {
          "type": [
            "integer",
            "null"
          ]
        },
        "session": {
          "type": [
            "string",
            "null"
          ]
        }
      }
    },
    "redundancy": {
      "type": "object",
      "required": [
        "combinations",
        "held"
      ],
      "properties": {
        "combinations": {
          "type": "array",
          "items": {
            "type": "object",
            "required": [
              "name",
              "terms"
            ],
            "properties": {
              "name": {
                "type": "string"
              },
              "terms": {
                "type": "array",
                "items": {
                  "type": "array",
                  "prefixItems": [
                    {
                      "type": "string"
                    },
                    {
                      "type": "number"
                    }
                  ],
                  "minItems": 2,
                  "maxItems": 2
                }
              }
            }
          },
          "description": "The value of name is the sum of coefficient * parameter over terms."
        },
        "held": {
          "type": "array",
          "items": {
            "type": "object",
            "required": [
              "name",
              "reason"
            ],
            "properties": {
              "name": {
                "type": "string"
              },
              "reason": {
                "type": "string"
              }
            }
          },
          "description": "Candidates that were not fitted."
        }
      }
    },
    "metric": {
      "type": "object",
      "required": [
        "name",
        "unit",
        "value"
      ],
      "properties": {
        "name": {
          "type": "string"
        },
        "unit": {
          "type": "string"
        },
        "value": {
          "type": [
            "number",
            "null"
          ]
        },
        "value_reason": {
          "type": [
            "string",
            "null"
          ]
        }
      },
      "allOf": [
        {
          "oneOf": [
            {
              "properties": {
                "value": {
                  "type": "null"
                },
                "value_reason": {
                  "type": "string",
                  "minLength": 1
                }
              },
              "required": [
                "value_reason"
              ]
            },
            {
              "properties": {
                "value": {
                  "not": {
                    "type": "null"
                  }
                },
                "value_reason": {
                  "type": "null"
                }
              }
            }
          ]
        }
      ]
    },
    "stage": {
      "type": "object",
      "required": [
        "stage",
        "status",
        "reason",
        "metrics",
        "artifacts"
      ],
      "properties": {
        "stage": {
          "type": "string"
        },
        "status": {
          "type": "string"
        },
        "reason": {
          "type": "string"
        },
        "metrics": {
          "type": "object",
          "additionalProperties": {
            "type": "object",
            "required": [
              "value",
              "unit"
            ],
            "properties": {
              "value": {},
              "unit": {
                "type": "string"
              }
            }
          }
        },
        "artifacts": {
          "type": "array",
          "items": {
            "type": "string"
          },
          "description": "File names."
        }
      }
    }
  }
}
```
