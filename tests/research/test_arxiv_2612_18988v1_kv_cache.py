"""AUTO-GENERATED test stub from arXiv:2612.18988v1

Title: Looking Without Seeing: Visual Grounding Is Frozen at the Prompt in Vision-Language Models
Technique: kv_cache
Metric: quality_score improved 10.0% vs baseline on unknown
Dimension(s): d25

Abstract excerpt:
  Vision-language models (VLMs) keep attending to image tokens while they generate, and many methods prune, amplify, or otherwise manipulate that generation-time attention. We ask what it adds once the prompt has been read. In option-based visual question answering, little. Cutting a model's access to

HUMAN ACTION REQUIRED: implement test_claim_validation below.
Replace the `pytest.skip` with real GPU validation code.
"""

from __future__ import annotations

import os
import pytest

_REAL_GPU = os.environ.get("DOJO_REAL_GPU", "0") == "1"


@pytest.mark.skipif(not _REAL_GPU, reason="requires DOJO_REAL_GPU=1")
class TestArXiv_2612_18988v1_kv_cache:
    """GPU-validated test for arXiv:2612.18988v1 — kv_cache."""

    PAPER_ID = "2612.18988v1"
    TECHNIQUE = "kv_cache"
    METRIC = "quality_score"
    CLAIMED_IMPROVEMENT_PCT = 10.0
    HARDWARE = "unknown"
    DIMENSION_IDS = ["d25"]

    def test_claim_validation(self, tmp_path):
        """Validate: kv_cache improves quality_score by 10.0% on unknown.

        TODO: implement — auto-generated stub awaiting GPU validation.
        """
        pytest.skip(
            f"{self.TECHNIQUE} claim validation not yet implemented — "
            f"see arXiv:{self.PAPER_ID}"
        )
