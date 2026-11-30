# SPDX-License-Identifier: Apache-2.0
"""One launch for the code predictor's seeded top-k draw and the code's embedding update on XPU.

It draws the same token as the torch path: torch.topk on XPU orders ties by ascending index, the probabilities are an fp32 softmax over the top-k scores, and the Gumbel noise is hashed from the seed, the position and the sorted rank."""

from __future__ import annotations

import torch

from sglang_omni.models.qwen3_tts.sampling_kernels import has_triton_runtime, tl, triton

# The selected tokens are ranked against each other in one tile of this width.
PREDICTOR_SAMPLER_MAX_TOP_K = 64
# note (jagdish): torch.topk on XPU takes another algorithm below 9, whose ties do not come in ascending index order.
PREDICTOR_SAMPLER_MIN_TOP_K = 9
# Radix-select digit width: 8 rounds of 16 candidates were the fastest on an Arc Pro B60.
DIGIT_BITS = 4
EMBEDDING_BLOCK = 1024


if has_triton_runtime():
    from sglang_omni.models.qwen3_tts.sampling_kernels import (
        fmix32,
        gumbel_from_hash,
        murmur3_mix,
    )

    @triton.jit
    def sample_top_k_and_gather_kernel(
        LOGITS,
        logits_row_stride,
        TEMPERATURES,
        TOP_KS,
        SEEDS,
        POSITIONS,
        CODES,
        codes_row_stride,
        EMBEDDING_TABLE,
        embedding_row_stride,
        GATHERED,
        gathered_row_stride,
        ACCUMULATED,
        accumulated_row_stride,
        PROJECTED_TABLE,
        PROJECTED,
        projected_row_stride,
        SCRATCH,
        VOCAB: tl.constexpr,
        HIDDEN: tl.constexpr,
        PROJECTED_SIZE: tl.constexpr,
        BLOCK_K: tl.constexpr,
        DIGIT_BITS: tl.constexpr,
        EMBEDDING_BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        tokens = tl.arange(0, VOCAB)
        temperature = tl.load(TEMPERATURES + row)
        # note (jagdish): +0.0 turns -0.0 into +0.0, which torch compares equal.
        scores = (
            tl.load(LOGITS + row * logits_row_stride + tokens).to(tl.float32)
            / temperature
            + 0.0
        )
        score_bits = scores.to(tl.uint32, bitcast=True)
        sortable_keys = tl.where(
            (score_bits >> 31) == 1, ~score_bits, score_bits | 0x80000000
        )
        top_k = tl.minimum(tl.maximum(tl.load(TOP_KS + row).to(tl.int32), 1), BLOCK_K)

        digits = tl.arange(0, 1 << DIGIT_BITS).to(tl.uint32)
        threshold = tl.zeros([], dtype=tl.uint32)
        for shift in tl.static_range(32 - DIGIT_BITS, -1, -DIGIT_BITS):
            candidates = threshold | (digits << shift)
            counts = tl.sum(
                (sortable_keys[None, :] >= candidates[:, None]).to(tl.int32), axis=1
            )
            threshold = threshold | (
                tl.max(tl.where(counts >= top_k, digits, 0), axis=0) << shift
            )

        above = sortable_keys > threshold
        tied = sortable_keys == threshold
        # note (jagdish): one scan counts both: tied tokens in the low 16 bits, tokens above the threshold above them.
        counts_through = tl.cumsum(
            tied.to(tl.int32) + (above.to(tl.int32) << 16), axis=0
        )
        above_before = (counts_through >> 16) - above.to(tl.int32)
        tied_before = (counts_through & 0xFFFF) - tied.to(tl.int32)
        needed_ties = top_k - tl.sum(above.to(tl.int32), axis=0)
        selected = above | (tied & (tied_before < needed_ties))
        slot = above_before + tl.minimum(tied_before, needed_ties)

        slots = tl.arange(0, BLOCK_K)
        tl.store(SCRATCH + row * BLOCK_K + slot, tokens, mask=selected)
        tl.debug_barrier()
        valid = slots < top_k
        slot_token = tl.load(SCRATCH + row * BLOCK_K + slots, mask=valid, other=0)
        slot_score = (
            tl.load(LOGITS + row * logits_row_stride + slot_token).to(tl.float32)
            / temperature
            + 0.0
        )
        slot_bits = slot_score.to(tl.uint32, bitcast=True)
        slot_key = tl.where(
            valid,
            tl.where((slot_bits >> 31) == 1, ~slot_bits, slot_bits | 0x80000000),
            0,
        )
        ahead = (slot_key[None, :] > slot_key[:, None]) | (
            (slot_key[None, :] == slot_key[:, None])
            & (slot_token[None, :] < slot_token[:, None])
        )
        rank = tl.sum((ahead & valid[None, :]).to(tl.int32), axis=1)

        peak = tl.max(tl.where(valid, slot_score, -float("inf")), axis=0)
        exponentials = tl.where(valid, tl.exp(slot_score - peak), 0.0)
        probabilities = exponentials / tl.sum(exponentials, axis=0)
        log_probabilities = tl.where(
            probabilities > 0, tl.log(probabilities), -float("inf")
        )

        seed = tl.load(SEEDS + row).to(tl.uint64)
        position = tl.load(POSITIONS + row).to(tl.uint32)
        hash_state = tl.zeros([BLOCK_K], dtype=tl.uint32)
        hash_state = murmur3_mix(hash_state, (seed & 0xFFFFFFFF).to(tl.uint32))
        hash_state = murmur3_mix(hash_state, ((seed >> 32) & 0xFFFFFFFF).to(tl.uint32))
        hash_state = murmur3_mix(hash_state, position)
        hash_state = murmur3_mix(hash_state, rank.to(tl.uint32))
        hash_state ^= 16
        hash_state = fmix32(hash_state)
        perturbed = tl.where(
            valid,
            log_probabilities.to(tl.float64) + gumbel_from_hash(hash_state),
            -float("inf"),
        )
        best = tl.max(perturbed, axis=0)
        best_rank = tl.min(tl.where(valid & (perturbed == best), rank, BLOCK_K), axis=0)
        code = tl.max(tl.where(valid & (rank == best_rank), slot_token, -1), axis=0)
        tl.store(CODES + row * codes_row_stride, code.to(tl.int64))

        for block_start in tl.static_range(0, HIDDEN, EMBEDDING_BLOCK):
            offsets = block_start + tl.arange(0, EMBEDDING_BLOCK)
            embedding = tl.load(EMBEDDING_TABLE + code * embedding_row_stride + offsets)
            tl.store(GATHERED + row * gathered_row_stride + offsets, embedding)
            running_sum = tl.load(ACCUMULATED + row * accumulated_row_stride + offsets)
            tl.store(
                ACCUMULATED + row * accumulated_row_stride + offsets,
                running_sum + embedding,
            )
        for block_start in tl.static_range(0, PROJECTED_SIZE, EMBEDDING_BLOCK):
            offsets = block_start + tl.arange(0, EMBEDDING_BLOCK)
            projected = tl.load(PROJECTED_TABLE + code * PROJECTED_SIZE + offsets)
            tl.store(PROJECTED + row * projected_row_stride + offsets, projected)

else:
    sample_top_k_and_gather_kernel = None


def sample_top_k_and_gather(
    *,
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    seeds: torch.Tensor,
    positions: torch.Tensor,
    codes: torch.Tensor,
    embedding_table: torch.Tensor,
    gathered: torch.Tensor,
    accumulated: torch.Tensor,
    projected_table: torch.Tensor | None,
    projected: torch.Tensor | None,
    scratch: torch.Tensor,
    max_top_k: int,
) -> bool:
    """Draw each row's code into codes and write its embedding rows; False when the shapes do not fit, leaving every output untouched."""
    rows, vocab = logits.shape
    hidden = embedding_table.shape[1]
    projected_size = 0 if projected_table is None else projected_table.shape[1]
    block_k = 1 << (max(max_top_k, 1) - 1).bit_length()
    if (
        sample_top_k_and_gather_kernel is None
        or max_top_k < PREDICTOR_SAMPLER_MIN_TOP_K
        or block_k > PREDICTOR_SAMPLER_MAX_TOP_K
        or vocab & (vocab - 1)
        or vocab != embedding_table.shape[0]
        or logits.stride(-1) != 1
        or hidden % EMBEDDING_BLOCK
        or projected_size % EMBEDDING_BLOCK
        or (projected_table is None) != (projected is None)
        or (projected_table is not None and not projected_table.is_contiguous())
        or gathered.shape[0] < rows
        or accumulated.shape[0] < rows
        or scratch.numel() < rows * block_k
    ):
        return False
    else:
        pass
    sample_top_k_and_gather_kernel[(rows,)](
        logits,
        logits.stride(0),
        temperatures,
        top_ks,
        seeds,
        positions,
        codes,
        codes.stride(0),
        embedding_table,
        embedding_table.stride(0),
        gathered,
        gathered.stride(0),
        accumulated,
        accumulated.stride(0),
        embedding_table if projected_table is None else projected_table,
        gathered if projected is None else projected,
        gathered.stride(0) if projected is None else projected.stride(0),
        scratch,
        VOCAB=vocab,
        HIDDEN=hidden,
        PROJECTED_SIZE=projected_size,
        BLOCK_K=block_k,
        DIGIT_BITS=DIGIT_BITS,
        EMBEDDING_BLOCK=EMBEDDING_BLOCK,
        num_warps=16,
    )
    return True
