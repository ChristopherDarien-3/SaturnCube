# Model families and optimizers

Narrative notes for the model families, added in successive versions, and the optimizers. The complete generated list of every registered entry is the [model catalog](../MODEL_CATALOG.md).

## Support tiers

Every registered entry has one support tier: `sc.tier_of("mamba")` asks for it and `sc.available(tier="research")` lists a tier.

| Tier | What it means | Which entries |
|---|---|---|
| `core` | Documented, tested and supported; the API may still change between 0.x releases, but a change is announced in the changelog. | the model families (vector, sequence, attention, memory, metric, graph, unsupervised, vision), wrappers, classical learners, and the data, benchmark, calibration, text, architecture and language-model code |
| `research` | Experiments: they learn and are tested, but their results come from small problems and they usually need tuning. | the alternative learning rules (`fa`, `dfa`, `forward_gradient`, `local_error`, `synthetic_gradients`, `equilibrium_propagation`, `contrastive_hebbian`, `predictive_coding`), the spiking / Hebbian bio models, and the deep-RL agents and bandits |
| `extensions` | Standalone toolboxes around the models, not part of training a network. | search, symbolic, codegen, cognition, verification and experiment-design tools |

The split is about what you can expect, not about quality: a research entry is not worse, it is just not a promise. The [model catalog](../MODEL_CATALOG.md) shows the tier of every entry.

## More families (v0.3)

### Unsupervised and self-supervised

`fit(X)` takes no labels; `transform(X)` returns the learned representation.

| Registry name | Class | Notes |
|---|---|---|
| `autoencoder` | `Autoencoder` | Also `reconstruct(X)`. |
| `denoising_ae` | `DenoisingAutoencoder` | Reconstructs clean input from noisy input. |
| `vae` | `VAE` | Variational autoencoder; also `sample(n)`. |
| `masked` | `MaskedPrediction` | Hide random features and predict them. |
| `contrastive` | `Contrastive` | SimCLR-style, InfoNCE (NT-Xent) objective. |
| `byol` | `BYOL` | Bootstrap latent learning, no negative pairs. |
| `deep_clustering` | `DeepClustering` | Autoencoder + k-means + DEC refinement; `predict(X)` gives cluster ids. |
| `hebbian` | `HebbianLearner` | Local rules, no gradients: `hebbian`, `oja`, `sanger`, `bcm`, `competitive`. |

```python
enc = sc.Contrastive(latent_dim=8, epochs=100).fit(X)
Z = enc.transform(X)

pca_like = sc.HebbianLearner(rule="sanger", n_components=2).fit(X)
```

Augmentations for the contrastive models are Gaussian noise plus feature dropout, which suits tabular data.

### Continual learning, replay, distillation, active learning

Strategies plug into any supervised model. For class-incremental learning, declare every class up front with `classes=`.

```python
model = sc.MLP(classes=[0, 1, 2, 3], strategies=[sc.Replay(capacity=200)])
model.learn_task(X_task1, y_task1)
model.learn_task(X_task2, y_task2)       # task 1 is not forgotten

student = sc.distill(teacher, sc.MLP(hidden=(8,)), X)       # knowledge distillation
idx = sc.query(model, X_pool, n=20, strategy="entropy")     # active learning: what to label next
model.partial_fit(X_new, y_new)                             # one epoch of online learning
```

Available: `Replay` (optionally `prioritized=True`), `EWC`, `LwF`, `distill`, `query` (`entropy`, `margin`, `least_confident`, `random`).
`examples/continual_learning.py` compares them. On the toy task, replay keeps task 1 at about 0.97 accuracy, EWC at about 0.66, and no strategy at about 0.43. LwF barely helps in this class-incremental setting, which is a known weakness of the method.

### Reinforcement learning and bandits

These use an environment (`reset()`, `step(a)`) instead of `fit(X, y)`.

```python
env = sc.GridWorld(size=4)
agent = sc.QLearning(alpha=0.2, epsilon=0.5, seed=0)
agent.train(env, episodes=800)
print(agent.evaluate(env))

bandit = sc.UCB1(n_arms=4)
rewards = sc.run_bandit(bandit, sc.BernoulliBandit([0.1, 0.2, 0.8, 0.3]), steps=2000)
```

Agents: `QLearning`, `SARSA`, `ExpectedSARSA`, `MonteCarloControl` (tabular, integer states). Bandits: `EpsilonGreedyBandit`, `UCB1`, `ThompsonBandit`, `LinUCB` (contextual). `PotentialShaping` wraps an environment with policy-preserving reward shaping.

## v0.4 families (overview)

Every model below uses the same `create(name)` / `fit` / `predict` / `evaluate` pattern unless noted. `sc.available(family)` lists names.

| Family | Models (registry names) |
|---|---|
| Learning rules (vector) | `forward_gradient`, `local_error`, `synthetic_gradients`, `equilibrium_propagation`, `contrastive_hebbian`, `predictive_coding`, plus `fa`, `dfa` |
| Sequence (X is `(n, T, d)` or integer tokens with `vocab_size=`) | `rnn`, `elman`, `jordan`, `lstm`, `gru`, `birnn`, `bilstm`, `bigru`, `ctrnn`, `neural_ssm`, `s4`, `mamba`, `plastic_rnn`, `esn`, `lsm`, `rtrl_rnn`, `cnn1d`, `tcn`; truncated BPTT via `tbptt=k`; next-token prediction via `fit(tokens)` |
| Attention | `transformer_encoder`, `transformer_decoder`, `linear_attention`, `local_attention`, `sparse_attention`, `multi_query`, `grouped_query`, `universal_transformer`, `memory_transformer`, `perceiver`, `ssm_attention_hybrid`, `recurrent_attention`, `retrieval_augmented`, `encoder_decoder`; layers `MultiHeadAttention` (MHA/MQA/GQA, cross-attention), `LinearAttention`, `TransformerLayer` |
| Memory | `hopfield`, `modern_hopfield`, `associative_memory`, `content_addressable_memory`, `product_key_memory`, `memory_network`, `kv_memory_network`, `ntm`, `dnc` |
| Metric / few-shot | `siamese`, `triplet`, `twin_tower`, `contrastive_embedding`, `prototypical`, `relation`, `matching` (few-shot: `predict(X, support=(Xs, ys))` on unseen classes) |
| Graph / tree / pointer | `gcn`, `gat`, `graphsage`, `gin`, `mpnn`, `rgcn`, `graph_transformer`, `ggnn`, `graph_net_recurrent`, `hypergraph`, `program_graph`, `tree_lstm`, `tree_nn`, `pointer_network`, `pointer_generator` (graphs: `sc.Graph`, `sc.Tree`) |
| Unsupervised (added) | `temporal_contrastive`, `latent_prediction`, `energy_based` |
| Deep RL (`train(env)`) | `dqn`, `double_dqn`, `dueling_dqn`, `prioritized_dqn`, `reinforce`, `actor_critic`, `a2c`, `ppo`, `trpo`, `sac`, `model_based_mpc`; `MaxEntIRL`, `PreferenceRewardModel` + `LearnedRewardEnv`; tabular `sarsa_lambda`, `dyna_q` |
| Meta / transfer | `MAML`, `Reptile` (with `SineTasks`, `GaussianTasks`), `transfer`, `fit_curriculum`, `fit_self_paced`, `GenerativeReplay` |
| Optimizers (added) | `cg`, `coordinate_descent`, `shampoo`, `kfac`, `natural_gradient` |

Notes: the alternative learning rules (`forward_gradient`, `local_error`, `synthetic_gradients`, `equilibrium_propagation`, `contrastive_hebbian`, `predictive_coding`) are research-style methods. They learn the easy blob task in `tests/test_rules.py` but are not reliable with default settings on harder problems such as XOR-like data; expect to tune them. Environments need `obs_dim` and either `n_actions` or `action_dim`/`action_high` (see `sc.OneHotObs`, `sc.PointMass`). `ModelBasedMPC` on one-hot discrete observations needs `project=` to keep predicted states valid. Graphs use dense adjacency, so they suit up to a few thousand nodes in total.

## Images and biologically inspired models (v0.6)

| Registry name | Class | Notes |
|---|---|---|
| `cnn` | `CNN` | Compact ResNet-style convolutional network (residual stages, batch norm, global pooling). Images as `(n, C, H, W)` or `(n, H, W)`; classification or regression. |
| `snn` | `SpikingNetwork` | Leaky integrate-and-fire neurons trained with surrogate gradients. `encoding="direct"` or `"rate"`; `firing_rates(X)` reports sparsity. |
| `som` | `SelfOrganizingMap` | Kohonen map: unsupervised, topology-preserving. `transform`, `u_matrix`, `hit_map`, `quantization_error`, `topographic_error`, and `label_units` + `classify` for classification. |

```python
import saturncube as sc

cnn = sc.CNN(width=16, epochs=25).fit(images, labels)          # images: (n, 1, 16, 16)
snn = sc.SpikingNetwork(hidden=(64,), n_steps=16, encoding="rate").fit(X, y)
print(snn.firing_rates(X))                                     # e.g. [0.2]: neurons fire on ~20% of time steps

som = sc.SelfOrganizingMap(grid=(10, 10)).fit(X)
som.transform(X)                                               # (row, col) of each sample's best-matching unit
som.label_units(X, y); som.classify(X_new)
```

In the test suite the CNN reaches 100% on a task where the pattern's position is random while a flat MLP reaches 60%,
and the SOM unfolds into an ordered grid on uniform data (topographic error near 0).

## Search, symbolic, memory and other tools (v0.5)

Besides the `fit` / `predict` models, SaturnCube includes a set of commonly used building blocks. They are plain
Python classes that work together on **Python code**; `examples/python_pipeline.py` wires several of them into one loop
(retrieve a similar solved case, synthesize a program from examples, verify it, store it).

| Area | Techniques |
|---|---|
| Search and optimization | `GeneticAlgorithm` (typed genes), `SuccessiveHalving` (+ `RandomSearch` baseline), `SimulatedAnnealing` |
| Program synthesis and symbolic reasoning | `EnumerativeSynthesizer` (programs from input/output examples); `Datalog` forward chaining with `python_facts` (call graph, assignments and reads from any Python source); `check_python` / `run_py` (restricted, step-limited evaluator for small generated functions) |
| Memory and retrieval | `BM25Index`, `VectorStore` (cosine k-NN, optional LSH) with `HashingEmbedder`, `CaseLibrary` (case-based memory with forgetting and consolidation) |
| Learning strategies | `SM2Scheduler` (spaced repetition), `InterleavedPractice`, `RevisionLoop` (predict-act-observe-revise) with `MetacognitiveMonitor` (calibration, abstention) |
| Verification and testing | `UnitTests` (backends `python` and `python-subprocess`), `PythonSandbox` (child process with CPU / memory / time limits), `check_property` / `differential_test` with shrinking |
| Code generation | `GrammarGenerator` with `PY_GRAMMAR` (supports guidance), `TemplateFiller` (sketch synthesis), `BPETokenizer` |
| Experiment design and statistics | `RandomArchitectureGenerator` (typed module graphs, seed-reproducible, budgeted) with `ablate_module` / `ablate_edge` / `execute`; `latin_hypercube`, `full_factorial`; `bootstrap_ci`, `permutation_test`, `holm_correction` |
| Classical ML | `RandomForest`, `DecisionTree`, `KMeans`, `NaiveBayes` (same `fit` / `predict` / `evaluate` as the neural models) |

```python
import saturncube as sc

examples = [((a, b), max(a, b)) for a in range(-3, 4) for b in range(-3, 4)]
synth = sc.EnumerativeSynthesizer(["x", "y"], max_size=7)
src = synth.to_function(synth.synthesize(examples))        # "def f(x, y):\n    return (y if x < y else x)\n"

sc.UnitTests("f", examples).run(src).ok                    # True: checked in the restricted evaluator
sc.UnitTests("f", examples, backend="python-subprocess").run(src).ok   # or in a resource-limited child process

best, fitness = sc.GeneticAlgorithm(lambda g: -sum(x * x for x in g), [("float", -5, 5)] * 4, seed=0).run()
```

**Safety.** `run_py` only accepts a small side-effect-free subset of Python (no imports, attributes, comprehensions,
exponentiation, ...) and has a step limit, but it is a convenience for checking small generated functions, **not** a
security boundary. `PythonSandbox` adds process-level CPU, memory, file-size and time limits and kills runaway
processes, but provides no network or filesystem isolation. Run untrusted code in a container or VM.

## Optimizers

Any model can be trained with any of these, with `optimizer="..."`:

`sgd`, `momentum`, `nesterov`, `adagrad`, `rmsprop`, `adadelta`, `adam` (default), `adamw`, `adamax`, `amsgrad`, `radam`, `adafactor`, `lamb`, `lion`, `lbfgs`

```python
model = sc.MLP(optimizer="lion", lr=3e-4)
model = sc.MLP(optimizer="sgd", optimizer_kwargs={"momentum": 0.9})
model = sc.MLP(optimizer="lbfgs", batch_size=len(X_train))   # full-batch works best
```

If `lr` is not given, each optimizer uses its own starting learning rate (`saturncube.optim.DEFAULT_LR`). Most are the `torch.optim` implementations; Lion and LAMB are implemented here.
