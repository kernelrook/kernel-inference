"""Speculative decoding: SpecRunner (the target side) and one Proposer (the draft side) per method."""

from kernel_inference.utils import Registry

# method name -> "module:Class" of its Proposer, loaded on use so this package imports no method's code
PROPOSERS = Registry[str]("Speculative proposer")
PROPOSERS.register("mtp")("kernel_inference.spec.mtp.proposer:MTPProposer")

__all__ = ["PROPOSERS"]
