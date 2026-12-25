"""Base and tool frames of each measurement session (#295).

``measurements.sessions.per_session`` names the frames that differ between
sessions; the joint parameters are always shared. The session of each posture
comes from the CSV column ``session_id``. See
docs/decisions/calibration-measurement-extensions.md.

``calib_config`` keys: ``sessions`` (the parsed settings), ``sample_session``
(the label of each posture, sliced with the measurements) and
``session_labels`` (the sessions of the fit, whose frames are parameters).
"""

from typing import Dict, List, Optional

import numpy as np

from ..utils.error_handling import CalibrationError, ConfigurationError

FRAMES = ("base", "tool")
_KEYS = ("per_session", "validation_frames")


class SessionError(CalibrationError):
    """The sessions of the measurements do not fit the settings."""


def parse_sessions(table) -> Optional[dict]:
    """Validate ``measurements.sessions``; ``None`` when it is absent.

    Args:
        table: ``per_session``: list of ``base`` and/or ``tool`` (empty: one
            frame each for all sessions). ``validation_frames``:
            ``{session: [CSV rows]}``, the postures of the validation file
            that estimate the frames of a session that is not in the fit.

    Raises:
        ConfigurationError: naming the key.
    """
    if table is None:
        return None
    where = "measurements.sessions"
    if not isinstance(table, dict):
        raise ConfigurationError(f"{where} must be a mapping, got {table!r}")
    unknown = sorted(str(k) for k in set(table) - set(_KEYS))
    if unknown:
        raise ConfigurationError(
            f"{where}: unknown keys {unknown}, expected {list(_KEYS)}"
        )
    per_session = table.get("per_session")
    if (
        not isinstance(per_session, (list, tuple))
        or any(f not in FRAMES for f in per_session)
        or len(set(per_session)) != len(per_session)
    ):
        raise ConfigurationError(
            f"{where}.per_session must list frames among {list(FRAMES)}, "
            f"got {per_session!r}"
        )
    rows = table.get("validation_frames") or {}
    if not isinstance(rows, dict):
        raise ConfigurationError(
            f"{where}.validation_frames must map a session to a list of CSV "
            f"rows, got {rows!r}"
        )
    if rows and not per_session:
        raise ConfigurationError(
            f"{where}.validation_frames needs a frame in per_session"
        )
    out = {}
    for key, value in rows.items():
        label = str(key)
        if label in out:
            raise ConfigurationError(
                f"{where}.validation_frames.{key} is defined twice"
            )
        if (
            not isinstance(value, (list, tuple))
            or not value
            or any(isinstance(r, bool) or not isinstance(r, int) for r in value)
            or min(value) < 0
            or len(set(value)) != len(value)
        ):
            raise ConfigurationError(
                f"{where}.validation_frames.{key} must list distinct CSV rows, "
                f"counted from 0 after the header, got {value!r}"
            )
        out[label] = list(value)
    return {
        "per_session": [f for f in FRAMES if f in per_session],
        "validation_frames": out,
    }


def per_session_frames(calib_config) -> List[str]:
    """The frames that differ between sessions; empty by default."""
    return (calib_config.get("sessions") or {}).get("per_session", [])


def set_sample_sessions(calib_config, labels) -> None:
    """Set the session of each fitted posture, and hence the fitted sessions."""
    calib_config["sample_session"] = labels
    calib_config["session_labels"] = (
        None if labels is None else list(dict.fromkeys(labels))
    )


def session_name(name, session) -> str:
    """``name`` of one session's parameter; unchanged for a shared frame."""
    return name if session is None else f"{name}_{session}"


def frame_labels(calib_config, frame) -> list:
    """The sessions with their own ``frame``; ``[None]`` when it is shared."""
    if frame not in per_session_frames(calib_config):
        return [None]
    labels = calib_config.get("session_labels")
    if not labels:
        raise SessionError(
            "measurements.sessions is set but the sessions of the postures are "
            "unknown: load the data before creating the parameter list"
        )
    return list(labels)


def posture_sessions(calib_config, n_samples) -> Optional[np.ndarray]:
    """The session of each evaluated posture; ``None`` without session frames.

    Raises:
        SessionError: ``sample_session`` does not give one label per posture,
            or gives a session that has no frames.
    """
    if not per_session_frames(calib_config):
        return None
    labels = calib_config.get("sample_session")
    if labels is None or len(labels) != n_samples:
        raise SessionError(
            "measurements.sessions is set: calib_config['sample_session'] must "
            f"give the session of each of the {n_samples} postures, got "
            f"{None if labels is None else len(labels)}"
        )
    known = calib_config.get("session_labels") or []
    unknown = sorted({str(s) for s in labels if s not in known})
    if unknown:
        raise SessionError(f"sessions {unknown} have no frames; fitted: {known}")
    return np.asarray(labels, dtype=object)


def session_groups(calib_config, frame, n_samples) -> list:
    """``(label, posture indices)`` of each ``frame``.

    One group ``(None, every posture)`` when the frame is shared.

    Raises:
        SessionError: a session has no posture.
    """
    labels = posture_sessions(calib_config, n_samples)
    groups = [
        (s, np.arange(n_samples) if s is None else np.flatnonzero(labels == s))
        for s in frame_labels(calib_config, frame)
    ]
    empty = [s for s, idx in groups if len(idx) == 0]
    if empty and n_samples:
        raise SessionError(f"sessions {empty} have no postures")
    return groups


def observed_sessions(observations, calib_config, path) -> Optional[np.ndarray]:
    """Session label of each valid posture; ``None`` without session frames.

    Raises:
        SessionError: a posture has no session.
    """
    if not per_session_frames(calib_config):
        return None
    keep = observations.mask
    labels = observations.session[keep]
    empty = [
        int(r) for r, s in zip(observations.sample_index[keep], labels) if not str(s)
    ]
    if len(empty) == len(labels):
        raise SessionError(
            f"{path}: measurements.sessions is set but the 'session_id' column "
            "is missing or empty"
        )
    if empty:
        more = f" and {len(empty) - 10} more" if len(empty) > 10 else ""
        raise SessionError(
            f"{path}: no session_id in CSV rows {empty[:10]}{more} (counted "
            "from 0 after the header)"
        )
    return labels


def validation_frame_postures(
    observations, labels, calib_config, path
) -> Dict[str, np.ndarray]:
    """Postures that estimate the frames of each session that is not fitted.

    Args:
        observations: the validation measurements
        labels: their sessions, from :func:`observed_sessions`

    Returns:
        ``{session: indices among the valid postures}``. These postures must
        not be scored.

    Raises:
        SessionError: a session of the file is neither fitted nor in
            ``validation_frames``, or an entry of it does not match the file.
    """
    if labels is None:
        return {}
    fitted = calib_config["session_labels"]
    rows = calib_config["sessions"]["validation_frames"]
    key = "measurements.sessions.validation_frames"
    new = [s for s in dict.fromkeys(labels) if s not in fitted]
    missing = [s for s in new if s not in rows]
    if missing:
        raise SessionError(
            f"{path}: sessions {missing} are not in the fit (fitted: {fitted}), "
            f"so their {' and '.join(per_session_frames(calib_config))} frames "
            f"are unknown. List in {key} the CSV rows that estimate them; those "
            "postures are not scored"
        )
    unused = [s for s in rows if s not in new]
    if unused:
        raise SessionError(
            f"{key}: sessions {unused} are in the fit or not in {path}; list "
            "only validation sessions that are not fitted"
        )
    position = {
        int(r): i for i, r in enumerate(observations.sample_index[observations.mask])
    }
    out = {}
    for s in new:
        wrong = [r for r in rows[s] if r not in position or labels[position[r]] != s]
        if wrong:
            raise SessionError(
                f"{key}.{s}: CSV rows {wrong} of {path} are not postures of "
                f"session '{s}' (rows counted from 0 after the header)"
            )
        out[s] = np.array(sorted(position[r] for r in rows[s]))
        if len(out[s]) == np.sum(labels == s):
            raise SessionError(
                f"{key}.{s} lists every posture of session '{s}': none is left "
                "to score"
            )
    return out
