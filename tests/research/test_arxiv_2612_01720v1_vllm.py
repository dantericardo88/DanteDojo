"""AUTO-GENERATED test stub from arXiv:2612.01720v1

Title: PéPITE: Position-Preserving Image Token Exclusion for Efficient GUI Grounding
Technique: vllm
Metric: tokens_per_sec improved 10.0% vs baseline on unknown
Dimension(s): d31

Abstract excerpt:
  GUI-grounding models, which map a natural-language instruction and a screenshot to a click position, are core to computer-use agents, and image tokens account for most of their serving cost: prefill compute, KV-cache memory, and image-embedding-cache capacity. We introduce Position-Preserving Image 

HUMAN ACTION REQUIRED: implement test_claim_validation below.
Replace the `pytest.skip` with real GPU validation code.
"""

from __future__ import annotations

import os
import pytest

_REAL_GPU = os.environ.get("DOJO_REAL_GPU", "0") == "1"


@pytest.mark.skipif(not _REAL_GPU, reason="requires DOJO_REAL_GPU=1")
class TestArXiv_2612_01720v1_vllm:
    """GPU-validated test for arXiv:2612.01720v1 — vllm."""

    PAPER_ID = "2612.01720v1"
    TECHNIQUE = "vllm"
    METRIC = "tokens_per_sec"
    CLAIMED_IMPROVEMENT_PCT = 10.0
    HARDWARE = "unknown"
    DIMENSION_IDS = ["d31"]

    def test_claim_validation(self, tmp_path):
        """Validate: vllm improves tokens_per_sec by 10.0% on unknown.

        TODO: implement — auto-generated stub awaiting GPU validation.
        """
        pytest.skip(
            f"{self.TECHNIQUE} claim validation not yet implemented — "
            f"see arXiv:{self.PAPER_ID}"
        )
