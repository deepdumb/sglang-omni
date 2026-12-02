# SPDX-License-Identifier: Apache-2.0
"""The XPU code-predictor sampler draws the torch path's tokens and writes their embedding rows."""

from __future__ import annotations

import pytest
import torch
from sglang.srt.layers.sampler import multinomial_with_seed

from sglang_omni.models.qwen3_tts.xpu_predictor_sampler import (
    PREDICTOR_SAMPLER_MAX_TOP_K,
    PREDICTOR_SAMPLER_MIN_TOP_K,
    sample_top_k_and_gather,
)
from sglang_omni.platforms import current_platform

pytestmark = [
    pytest.mark.accelerator,
    pytest.mark.skipif(not current_platform.is_xpu(), reason="Requires an XPU"),
]

VOCAB = 2048
HIDDEN = 2048
PROJECTED_SIZE = 1024


def torch_path_codes(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    seeds: torch.Tensor,
    positions: torch.Tensor,
    max_top_k: int,
) -> torch.Tensor:
    scores = logits.float() / temperatures.unsqueeze(1)
    sorted_scores, sorted_tokens = torch.topk(scores, max_top_k, dim=-1)
    kept = torch.arange(max_top_k, device=logits.device)[None] < top_ks[:, None]
    probabilities = torch.softmax(sorted_scores.masked_fill(~kept, -float("inf")), -1)
    log_probabilities = torch.where(
        probabilities > 0,
        torch.log(probabilities),
        torch.full_like(probabilities, -float("inf")),
    )
    ranks = multinomial_with_seed(log_probabilities, seeds, positions).view(-1)
    return sorted_tokens.gather(1, ranks[:, None]).view(-1)


@pytest.mark.parametrize(
    "logit_scale,top_k,max_top_k,has_ties,has_projection",
    [
        (3.0, 50, 50, False, True),
        (0.5, 50, 50, True, True),
        (30.0, 50, 50, False, False),
        (3.0, 1, 50, True, True),
        (3.0, 20, 20, False, True),
        (3.0, 9, 9, True, True),
        (3.0, 64, 64, True, False),
    ],
)
def test_draws_the_torch_path_tokens_and_writes_their_rows(
    logit_scale: float,
    top_k: int,
    max_top_k: int,
    has_ties: bool,
    has_projection: bool,
) -> None:
    device = torch.device(current_platform.device_type)
    generator = torch.Generator().manual_seed(top_k)
    rows = 4096
    logits = (torch.randn(rows, VOCAB, generator=generator) * logit_scale).to(
        device, torch.bfloat16
    )
    if has_ties:
        logits = (logits * 2).round() / 2
    else:
        pass
    temperatures = torch.full((rows,), 0.9, device=device)
    top_ks = torch.full((rows,), top_k, device=device, dtype=torch.long)
    seeds = torch.randint(0, 2**62, (rows,), generator=generator).to(device)
    positions = torch.randint(0, 2**31, (rows,), generator=generator).to(device)
    embedding_table = torch.randn(VOCAB, HIDDEN, generator=generator).to(
        device, torch.bfloat16
    )
    projected_table = (
        torch.randn(VOCAB, PROJECTED_SIZE, generator=generator).to(
            device, torch.bfloat16
        )
        if has_projection
        else None
    )
    codes = torch.empty(rows, device=device, dtype=torch.long)
    gathered = torch.empty(rows, HIDDEN, device=device, dtype=torch.bfloat16)
    initial_sum = torch.randn(rows, HIDDEN, generator=generator).to(
        device, torch.bfloat16
    )
    accumulated = initial_sum.clone()
    projected = (
        torch.empty(rows, PROJECTED_SIZE, device=device, dtype=torch.bfloat16)
        if has_projection
        else None
    )

    assert sample_top_k_and_gather(
        logits=logits,
        temperatures=temperatures,
        top_ks=top_ks,
        seeds=seeds,
        positions=positions,
        codes=codes,
        embedding_table=embedding_table,
        gathered=gathered,
        accumulated=accumulated,
        projected_table=projected_table,
        projected=projected,
        scratch=torch.empty(
            rows * PREDICTOR_SAMPLER_MAX_TOP_K, device=device, dtype=torch.int32
        ),
        max_top_k=max_top_k,
    )

    expected = torch_path_codes(
        logits, temperatures, top_ks, seeds, positions, max_top_k
    )
    assert torch.equal(codes, expected)
    assert torch.equal(gathered, embedding_table[expected])
    assert torch.equal(accumulated, initial_sum + embedding_table[expected])
    if has_projection:
        assert torch.equal(projected, projected_table[expected])
    else:
        pass


def test_leaves_small_top_k_rows_to_the_torch_path() -> None:
    """torch.topk on XPU orders ties another way below 9, so drawing those rows here picked other tokens."""
    device = torch.device(current_platform.device_type)
    logits = torch.zeros(2, VOCAB, device=device, dtype=torch.bfloat16)
    codes = torch.full((2,), -1, device=device, dtype=torch.long)
    accumulated = torch.zeros(2, HIDDEN, device=device, dtype=torch.bfloat16)

    assert not sample_top_k_and_gather(
        logits=logits,
        temperatures=torch.ones(2, device=device),
        top_ks=torch.ones(2, device=device, dtype=torch.long),
        seeds=torch.zeros(2, device=device, dtype=torch.long),
        positions=torch.zeros(2, device=device, dtype=torch.long),
        codes=codes,
        embedding_table=torch.ones(VOCAB, HIDDEN, device=device, dtype=torch.bfloat16),
        gathered=torch.empty(2, HIDDEN, device=device, dtype=torch.bfloat16),
        accumulated=accumulated,
        projected_table=None,
        projected=None,
        scratch=torch.empty(
            2 * PREDICTOR_SAMPLER_MAX_TOP_K, device=device, dtype=torch.int32
        ),
        max_top_k=PREDICTOR_SAMPLER_MIN_TOP_K - 1,
    )
    assert codes.tolist() == [-1, -1]
    assert not accumulated.any()
