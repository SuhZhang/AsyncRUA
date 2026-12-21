"""Register Command Correction with vLLM without loading GPU kernels in the driver."""

from vllm.v1.worker.gpu.spec_decode.speculator_config import register_speculative_method
from vllm.v1.worker.gpu.spec_decode.suffix.config import SuffixSpeculatorConfig

METHOD = "asyncrua"


class CommandCorrectionConfig(SuffixSpeculatorConfig):
    speculator_class = "asyncrua.draft_reuse.CommandCorrectionSpeculator"


def register_command_correction() -> None:
    register_speculative_method(METHOD, f"{__name__}.CommandCorrectionConfig")
