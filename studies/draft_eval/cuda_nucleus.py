"""vLLM 0.36 writer-only logits processor. Native top_p is set to 1."""

from vllm.v1.worker.gpu.sample.logits_processor import LogitsProcessor
from nucleus import filter_mass


class PilotNucleus(LogitsProcessor):
    applied = 0

    def add_request(self, req_idx, sampling_params):
        return sampling_params.temperature > 0

    def apply(self, logits, ctx):
        # A wave contains either all initial Qwen draws or all greedy repairs.
        # This filter retains every maximizer, so greedy outputs are invariant.
        type(self).applied += 1
        return filter_mass(logits)
