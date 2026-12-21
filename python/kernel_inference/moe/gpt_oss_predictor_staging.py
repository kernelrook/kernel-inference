"""Reserved GPU staging, with demand-only persistent admission and graph-safe copies."""
from __future__ import annotations

import torch


class GptOssStaging:
    def __init__(self, cache, *, slots=1, budget=1, candidates=None):
        if cache.decode_target != 'gpu' or cache.cpu_layer_ids or cache.policy.name not in ('lru', 'exp-score', 'predictive'):
            raise ValueError('Predictive staging requires GPU offload and independent LRU/exp-score placement')
        if not cache._copy_fused_ok or cache._unpinned_layers:
            raise ValueError('Predictive staging requires mapped pinned RAM banks and the fused copy plan')
        if cache.prefetch is not None:
            raise ValueError('GPU staging requires --moe-prefetch-scheduler none')
        persistent = cache.cache_size - slots
        if slots < 1 or not 0 <= budget <= slots or persistent < cache.num_experts:
            raise ValueError('Invalid staging capacity or transfer budget')
        if cache.prefill_overlap and persistent < 2 * cache.num_experts:
            raise ValueError('Persistent cache must fit the prefill double buffer')
        self.cache, self.slots, self.budget = cache, slots, budget
        self.candidates = candidates
        self.total_slots = cache.cache_size
        cache.cache_size = persistent
        cache.id_of_slot = cache.id_of_slot[:persistent]
        cache.usage = cache.usage[:persistent]
        cache.reset()
        self.stream = torch.cuda.Stream(device=cache.device)
        self.stage_map = torch.full((cache.num_experts,), -1, device=cache.device, dtype=torch.int32)
        self.stage_src = torch.empty(slots, device=cache.device, dtype=torch.int32)
        self.stage_dst = torch.empty_like(self.stage_src)
        self.stage_count = torch.zeros(1, device=cache.device, dtype=torch.int64)
        self.expert_bytes = max(sum(rows) for rows in cache._row_bytes)
        self.runtime = None

    def copy_predictions(self, layer):
        from kernel_inference.kernel.fast_index_copy import fast_index_copy_multi_jit
        fast_index_copy_multi_jit(self.cache._copy_dst_ptrs_pool[self.cache.pool_of_layer[layer]], self.cache._copy_src_ptrs[layer],
            self.cache._copy_feat_bytes[self.cache.layer_layout[layer]], self.stage_dst, self.stage_src, self.stage_count)

    def copy_demand(self, layer):
        from kernel_inference.kernel.fast_index_copy import fast_index_copy_mixed_jit
        cache = self.cache
        fast_index_copy_mixed_jit(cache._copy_dst_ptrs_pool[cache.pool_of_layer[layer]], cache._copy_src_ptrs[layer], cache._copy_feat_bytes[cache.layer_layout[layer]],
                                 cache.evict_slots, cache.src_indices, cache.num_indices, self.stage_map)


class PredictiveAdmission:
    """Admit top forecasts into persistent LRU slots while attention runs, with no reserved slots."""

    def __init__(self, cache, *, candidates):
        if cache.decode_target != 'gpu' or cache.cpu_layer_ids or cache.policy.name != 'lru':
            raise ValueError('Predictive admission requires GPU offload and LRU placement')
        if not cache._copy_fused_ok or cache._unpinned_layers:
            raise ValueError('Predictive admission requires mapped pinned RAM banks and the fused copy plan')
        if cache.prefetch is not None:
            raise ValueError('Predictive admission requires --moe-prefetch-scheduler none')
        if not 1 <= candidates <= cache.cache_size - cache.num_experts:
            raise ValueError('Invalid admission candidate count')
        self.cache, self.candidates = cache, candidates
        self.stream = torch.cuda.Stream(device=cache.device)
        self.slots = torch.empty(candidates, device=cache.device, dtype=torch.int32)
        self.src = torch.empty_like(self.slots)
        self.dst = torch.empty_like(self.slots)
        self.stage_count = torch.zeros(1, device=cache.device, dtype=torch.int64)
        self.stage_map = torch.full((cache.num_experts,), -1, device=cache.device, dtype=torch.int32)
        self.expert_bytes = max(sum(rows) for rows in cache._row_bytes)

    def admit(self, layer, predicted):
        import triton
        from flashlib.kernels.slot_cache import lru_ensure
        from kernel_inference.kernel.fast_index_copy import fast_index_copy_multi_jit
        from .gpt_oss_predictor_kernels import mark_admitted
        cache = self.cache
        # Resident candidates are only touched; the demand path then sees every admitted expert as a hit.
        lru_ensure(predicted[0, :self.candidates], cache.slot_for_id.view(-1), cache.id_of_slot, cache.usage,
                   cache.step, self.slots, self.src, self.dst, self.stage_count,
                   id_base=layer * cache.num_experts)
        fast_index_copy_multi_jit(cache._copy_dst_ptrs_pool[cache.pool_of_layer[layer]], cache._copy_src_ptrs[layer], cache._copy_feat_bytes[cache.layer_layout[layer]],
                                  self.dst, self.src, self.stage_count, blocks_per_bank=cache._copy_blocks_per_bank)
        mark_admitted[(1,)](self.src, self.dst, self.stage_count, self.stage_map, E=cache.num_experts,
                            BLOCK_E=triton.next_power_of_2(cache.num_experts),
                            BLOCK_B=triton.next_power_of_2(self.candidates))
