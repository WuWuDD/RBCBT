"""Shared-cache client retaining old independent-sample identities for imports."""

from experiments.candidate_controls.usage import UsageClient
from src.utils.hashing import stable_hash


class CandidateClient(UsageClient):
    def _legacy_cache_key(self, prompt: str, temperature: float, max_tokens: int) -> str:
        key = super()._legacy_cache_key(prompt, temperature, max_tokens)
        sample = self.request_context.get("independent_sample")
        if sample:
            key = stable_hash({"original_key": key, "independent_sample": sample})
        return key
