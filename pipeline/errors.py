"""Typed errors. Each carries a `kind` that selects a recovery ladder (see LADDERS)."""


class PipelineError(Exception):
    kind = "OTHER"


class GateRequired(PipelineError):
    """A human review gate is pending. Batch mode saves state and exits."""
    kind = "GATE"


class ValidationError(PipelineError):
    kind = "OTHER"


class OutOfMemory(PipelineError):
    def __init__(self, msg="out of memory", device="gpu"):
        super().__init__(msg)
        self.kind = "OOM_GPU" if device == "gpu" else "OOM_RAM"


class DownloadError(PipelineError):
    kind = "DOWNLOAD"


class DiskLow(PipelineError):
    kind = "DISK_LOW"


class BadJson(PipelineError):
    kind = "BAD_JSON"


class TimeBudgetExceeded(PipelineError):
    kind = "TIME"


# Recovery ladders, spec section 4. Every ladder is finite.
LADDERS = {
    "OOM_GPU": ["clear_retry", "tiling", "cpu_offload", "lower_resolution", "fewer_frames", "smaller_model"],
    "OOM_RAM": ["restart", "low_mem_load", "one_worker", "smaller_model"],
    "DOWNLOAD": ["backoff_retry", "attached_dataset"],
    "DISK_LOW": ["clean_temp", "stop_and_backup"],
    "BAD_JSON": ["retry_with_error", "retry_with_error", "retry_with_error", "fixed_template"],
    "OTHER": ["retry", "retry"],
}
