# Representation-compatibility references

The [Platonic Representation
Hypothesis](https://arxiv.org/abs/2405.07987) documents increasing geometric
alignment across models and modalities. Geometric similarity does not by itself
show that one model can use another model's state.

[Model stitching](https://arxiv.org/abs/2303.11277) tests functional similarity
by composing parts of different networks. [Activation-space
transfer](https://arxiv.org/abs/2503.04429) further shows that learned mappings
can transfer selected interventions between some language models. A later
[causal-transfer study](https://arxiv.org/abs/2608.16347) finds that strong
representation retrieval may still fail to change generation, making model and
architecture qualification necessary.

The [Plato's Key
report](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) describes
a closed-form rotation and scale that transfers factual representations across
12 base language models. Its conventional similarity-based layer selection
performs poorly relative to selecting layers by functional transfer. The report
does not evaluate post-training utility, environment ordering, or regression
risk, and it did not link an accompanying paper, code release, or dataset when
this protocol was frozen.

This study therefore treats representation compatibility as a candidate input
feature. It is accepted only through held-out improvement in environment-effect
prediction; alignment quality alone is not an endpoint.
