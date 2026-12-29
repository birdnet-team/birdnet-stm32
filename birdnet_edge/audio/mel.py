"""Slaney mel scale, which places the bands of the frontend's filterbank.

Linear below 1 kHz (200/3 Hz per mel), logarithmic above (27 mels per factor
6.4). The values equal librosa's default scale (``htk=False``).
"""

import numpy as np

_F_SP = 200.0 / 3.0
_MIN_LOG_HZ = 1000.0
_MIN_LOG_MEL = _MIN_LOG_HZ / _F_SP  # 15.0
_LOGSTEP = np.log(6.4) / 27.0


def hz_to_mel(hz):
    """Slaney mel of a frequency in Hz."""
    hz = np.asarray(hz, dtype=np.float64)
    return np.where(
        hz >= _MIN_LOG_HZ,
        _MIN_LOG_MEL + np.log(np.maximum(hz, _MIN_LOG_HZ) / _MIN_LOG_HZ) / _LOGSTEP,
        hz / _F_SP,
    )


def mel_to_hz(mel):
    """Frequency in Hz of a Slaney mel value."""
    mel = np.asarray(mel, dtype=np.float64)
    return np.where(
        mel >= _MIN_LOG_MEL,
        _MIN_LOG_HZ * np.exp(_LOGSTEP * (np.maximum(mel, _MIN_LOG_MEL) - _MIN_LOG_MEL)),
        mel * _F_SP,
    )


def mel_frequencies(n_points: int, fmin: float, fmax: float) -> np.ndarray:
    """``n_points`` frequencies equally spaced on the Slaney mel scale, in Hz."""
    return mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_points))
