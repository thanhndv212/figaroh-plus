# Results

One result type for calibration and identification, and its file
`result.json` (#302). The names are
[experimental](stability.md#experimental-areas); the meaning of the file for a
given `schema_version` is not. The reasons for the design are in the
[decision record](https://github.com/thanhndv212/figaroh-plus/blob/devel/docs/decisions/result-file-and-script-api.md).

```python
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

- **Failed or rejected runs have no estimated values.** `read_result()` raises
  `InvalidResultError` for their files. With `allow_invalid=True` it returns
  the reasons and metrics.
- **A missing number is `null`** and the matching `*_reason` says why.
- **`estimate` is the complete value**, not a correction to add to `nominal`.
  A geometric error has the nominal value 0, so its estimate is the error.
- **`std` is an absolute standard deviation** in the unit of the parameter.
  Existing keys such as `std dev of estimated param` are percentages.
- **A frame is the pose of `child` in `parent`**: a point `p` in `child` is
  `R p + xyz` in `parent`. The parent `measurement` is the frame in which the
  measured poses are given. For a camera calibration, the poses are given in
  the frame named by `method.settings.measured_in`.
- **Dependent parameters** are described in `redundancy`. A base parameter is
  the sum of its terms, and `held` names the parameters that were not fitted.

## Parameters of your own

FIGAROH does not guess units. A custom identification parameter needs a
`unit` in its configuration:

```yaml
custom_parameters:
  drag:
    values: [0.0]
    per_joint: true
    unit: N·m·s²/rad²
```

A subclass that adds other parameters describes them:

```python
class TableCalibration(BaseCalibration):
    def result_parameters(self):
        return {"table_height": {"unit": "m", "description": "Height of the table."}}
```

Without this, `solve()` still works, `estimation_result()` raises an error that
names the parameter, and `archive_run()` raises a `UserWarning` and writes no
`result.json`. The archive keeps the reason: `no_result_file` in the run's
entry of `index.jsonl`, `null` when the file was written.

## Types and functions

::: figaroh.results.result
    options:
      members_order: source

::: figaroh.results.file

## JSON Schema

`figaroh.results.result_schema()` returns this schema.

```json
{% include-markdown "../../../src/figaroh/results/result.schema.json" %}
```
