"""Policy selector for bounded prediction staging with independent placement."""
from kernel_inference.moe.cache_policy import BasePolicy, create_policy, register_policy


@register_policy('predictive')
class PredictivePolicy(BasePolicy):
    """Use LRU/exp-score for demand admission and the shared speculative staging path."""

    def __init__(self, *, cache, base_policy='lru', **kwargs):
        if base_policy not in ('lru', 'exp-score'):
            raise ValueError('Predictive placement base must be lru or exp-score')
        self.base = create_policy(base_policy, cache=cache, **kwargs)

    def observe_access(self, obs):
        return self.base.observe_access(obs)

    def choose_victims(self, **kwargs):
        return self.base.choose_victims(**kwargs)

    def ensure(self, cache, layer_id, expert_ids):
        return self.base.ensure(cache, layer_id, expert_ids)

    def ensure_hybrid(self, cache, layer_id, expert_ids, max_fetch, fetch_fraction, *args, **kwargs):
        return self.base.ensure_hybrid(cache, layer_id, expert_ids, max_fetch, fetch_fraction, *args, **kwargs)

    def on_admit(self, **kwargs):
        return self.base.on_admit(**kwargs)

    def on_evict(self, **kwargs):
        return self.base.on_evict(**kwargs)
