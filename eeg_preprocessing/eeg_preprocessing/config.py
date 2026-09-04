from __future__ import annotations

from dataclasses import dataclass

PIPELINE_VERSION = "1.1.1"
DECISION_SCHEMA_VERSION = "1.0.0"


@dataclass(frozen=True)
class ProcessingConfig:
    eog_channel_index: int = 4
    notch_hz: float = 50.0
    l_freq: float = 2.0
    h_freq: float = 40.0
    ica_method: str = "infomax"
    ica_random_state: int = 97
    ica_max_iter: str = "auto"
    gap_threshold_s: float = 0.25
    psd_epoch_s: float = 2.0
    psd_overlap: float = 0.5
    psd_trim_percent: float = 10.0
    psd_min_epochs: int = 3
    psd_fmin: float = 2.0
    psd_fmax: float = 40.0


DEFAULT_CONFIG = ProcessingConfig()
