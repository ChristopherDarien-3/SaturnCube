# Roadmap

Planned direction (none of this exists yet): make SaturnCube a modular research and engineering framework on top of PyTorch, in stages.

1. Developer experience: more consistent model interfaces, sensible defaults, clearer error messages, more examples.
2. Architecture engineering (started: `sc.Architecture`, above): compose reusable blocks (attention, state-space, memory, convolution, recurrent) into custom architectures, with shape and compatibility checks, a way to register your own modules, and a summary or visualisation of the result. PyTorch stays reachable at every level.
3. Fine-tuning: integrate existing pretrained-model ecosystems rather than host models, with parameter-efficient methods such as LoRA, dataset pipelines, checkpoint management and evaluation.
4. Research tooling: architecture recipes, ablation and experiment tracking built on `sc.benchmark`, reproducible experiment configurations.

Other candidates:

- More biologically inspired models: STDP and reward-modulated STDP, liquid/LTC networks, neural cellular automata, ART, Hodgkin-Huxley neurons
- More search and planning: CMA-ES, NEAT, MAP-Elites, Bayesian optimization, A*, Monte Carlo tree search, SAT/SMT-based synthesis
- Program repair and mutation testing on top of the verification tools
- Text input inside `sc.benchmark`, subword tokenisation for `TextModel`; data preparation for graph data; larger image architectures and GPU benchmarking
