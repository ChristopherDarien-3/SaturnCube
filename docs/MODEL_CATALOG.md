# Models

The table below is generated from the registry by `python scripts/update_catalog.py`, so it always matches `sc.available()`. Narrative notes for each family are in [Model families and optimizers](guide/families.md).

<!-- registry-table:start -->
144 registered entries (`sc.available()`): 97 models, 4 classical learners, 2 wrappers, 21 agents and bandits, 20 tools.

`model` entries share one `fit` / `predict` / `evaluate` / `save` / `load` interface and expose `.module`. `classical` entries have `fit` / `predict` only. `wrapper` entries wrap another model and add calibration or averaging. `agent` entries learn from an environment or bandit instead of a dataset. `tool` entries are plain Python classes with their own methods. Build any of them with `sc.create(name, **kwargs)`.

The tier (`sc.tier_of`) says what to expect: core entries are documented, tested and supported; research entries are experiments whose results need tuning; extensions are standalone toolboxes around the models.

## vector (24)

Input: 2-D array `(n_samples, n_features)`.

| Registry name | Class | Kind | Tier | Description |
|---|---|---|---|---|
| `contrastive_hebbian` | `ContrastiveHebbian` | model | research | Contrastive Hebbian Learning: clamped-phase minus free-phase Hebbian statistics |
| `deep_ffn` | `DeepFeedforward` | model | core | Deep feedforward net: an MLP with deeper defaults, batch norm and dropout |
| `densenet` | `DenseNet` | model | core | Densely connected MLP: every layer receives all earlier features |
| `deq` | `DeepEquilibrium` | model | core | Deep Equilibrium Model with implicit-function-theorem backward pass |
| `dfa` | `DirectFeedbackAlignment` | model | research | MLP trained with Direct Feedback Alignment (output error sent to every hidden layer) |
| `elm` | `ExtremeLearningMachine` | model | core | Random frozen hidden layer; readout solved by ridge regression (no epochs) |
| `equilibrium_propagation` | `EquilibriumPropagation` | model | research | Equilibrium Propagation (Scellier & Bengio, 2017): a free phase, then a weakly nudged phase; the weight update is the contrast of the two equilibria divided by beta |
| `fa` | `FeedbackAlignment` | model | research | MLP trained with Feedback Alignment (random fixed backward weights) |
| `forward_gradient` | `ForwardGradient` | model | research | Forward-mode differentiation: the gradient is estimated from a single forward pass with a random tangent, g = (dL . v) v (Baydin et al., 2022) |
| `gated_moe` | `GatedMixtureOfExperts` | model | core | Sparsely-gated MoE: noisy top-k routing plus a load-balancing loss |
| `highway` | `Highway` | model | core | Highway network: learned gates mix transformed and carried features |
| `hypernet` | `Hypernetwork` | model | core | A hypernetwork generates a per-sample layer; an ordinary head reads it out |
| `implicit` | `ImplicitNetwork` | model | core | Implicit network: output defined by an equilibrium z = relu(Az + Bx) |
| `kan` | `KAN` | model | core | Kolmogorov-Arnold Network with B-spline edge functions |
| `local_error` | `LocalErrorLearning` | model | research | Local-gradient learning: every hidden layer has its own small classifier and is trained on its own loss only; nothing is backpropagated between layers |
| `mlp` | `MLP` | model | core | Multilayer perceptron |
| `moe` | `MixtureOfExperts` | model | core | Mixture of experts with a softmax router (dense by default, optional top_k) |
| `predictive_coding` | `PredictiveCoding` | model | research | Predictive-coding network (hierarchical when it has several hidden layers) |
| `product_key_memory` | `ProductKeyMemoryNet` | model | core | MLP with a large sparse product-key memory layer between input and head |
| `random_nn` | `RandomNeuralNetwork` | model | core | Gelenbe random neural network (spiking-queue neurons, positive weights) with a linear readout on the firing probabilities |
| `rbf` | `RBF` | model | core | Radial basis function network (centers/widths initialised from data, then trained) |
| `resnet` | `ResNet` | model | core | Residual MLP with pre-norm blocks |
| `senet` | `SqueezeExcitation` | model | core | Residual MLP whose blocks re-weight features with a squeeze-and-excitation gate |
| `synthetic_gradients` | `SyntheticGradients` | model | research | Decoupled training (Jaderberg et al., 2017): each layer is updated immediately using a gradient *predicted* from its activations; predictors learn from the true gradients that arrive from the layer above |

## vision (1)

Input: images as `(n, C, H, W)` or `(n, H, W)`.

| Registry name | Class | Kind | Tier | Description |
|---|---|---|---|---|
| `cnn` | `CNN` | model | core | Compact ResNet-style convolutional network for image classification or regression |

## bio (2)

| Registry name | Class | Kind | Tier | Description |
|---|---|---|---|---|
| `snn` | `SpikingNetwork` | model | research | Spiking neural network of leaky integrate-and-fire neurons, trained end to end with surrogate gradients |
| `som` | `SelfOrganizingMap` | model | research | Self-Organizing Map (Kohonen): a grid of units whose weight vectors move toward the data so that nearby units respond to similar inputs, giving a topology-preserving 2-D map without labels |

## sequence (33)

Input: `(n, T, d)` floats, or integer tokens `(n, T)` with `vocab_size=`.

| Registry name | Class | Kind | Tier | Description |
|---|---|---|---|---|
| `architecture` | `Architecture` | model | core | Stack sequence blocks (RNNs, state-space models, convolutions, attention, ...) into one model |
| `bigru` | `BidirectionalGRU` | model | core | Bidirectional GRU |
| `bilstm` | `BidirectionalLSTM` | model | core | Bidirectional LSTM |
| `birnn` | `BidirectionalRNN` | model | core | Bidirectional vanilla recurrent network |
| `cnn1d` | `CNN1D` | model | core | 1-D convolutional network over time: n_layers residual convolution blocks (kernel_size), then global pooling (readout 'mean' by default, or 'max') |
| `ctrnn` | `ContinuousTimeRNN` | model | core | Continuous-time RNN integrated with Euler steps (`dt`, `substeps`) |
| `elman` | `ElmanNetwork` | model | core | Elman network: the classic simple recurrent net (hidden state fed back as context) |
| `encoder_decoder` | `EncoderDecoderTransformer` | model | core | Sequence-to-sequence Transformer over integer tokens: fit(src, tgt), predict(src) |
| `esn` | `EchoStateNetwork` | model | core | Echo state network: fixed random recurrent reservoir, ridge-regression readout |
| `grouped_query` | `GroupedQueryTransformer` | model | core | Transformer with grouped-query attention: query heads share `n_kv_heads` key/value heads (2 by default) |
| `gru` | `GRU` | model | core | Gated recurrent unit network |
| `jordan` | `JordanNetwork` | model | core | Jordan network: the previous output, not the hidden state, is fed back |
| `linear_attention` | `LinearAttentionTransformer` | model | core | Transformer with linear attention (positive feature map instead of softmax), linear in sequence length |
| `local_attention` | `LocalAttentionTransformer` | model | core | Transformer whose attention is restricted to a local window (`window`) |
| `lsm` | `LiquidStateMachine` | model | core | Liquid state machine: spiking (LIF) reservoir + ridge readout |
| `lstm` | `LSTM` | model | core | Long short-term memory network |
| `mamba` | `Mamba` | model | core | Mamba-style selective state-space model |
| `memory_transformer` | `MemoryAugmentedTransformer` | model | core | Memory-augmented Transformer: learned memory slots (`n_memory`) take part in attention |
| `multi_query` | `MultiQueryTransformer` | model | core | Transformer with multi-query attention: all query heads share one key/value head |
| `neural_ssm` | `NeuralStateSpace` | model | core | Neural state-space model: stable latent linear dynamics with a nonlinear emission network |
| `perceiver` | `Perceiver` | model | core | Perceiver: a small latent array (`n_latents`) cross-attends to the input |
| `plastic_rnn` | `PlasticRNN` | model | core | Differentiable plasticity: an RNN with learned Hebbian fast weights |
| `recurrent_attention` | `RecurrentAttention` | model | core | Recurrent attention: a GRU controller repeatedly queries the whole input (`n_glimpses`) |
| `retrieval_augmented` | `RetrievalAugmented` | model | core | Retrieval-augmented model. `knowledge=(keys, values)`: keys (M, d_in) live in the same space as the (unnormalised) input features, values (M, d_v) are what the model may read. soft_topk=True replaces the hard top-k with softmax weights over all entries and trainable_keys / trainable_values let training move the knowledge base itself |
| `rnn` | `SimpleRNN` | model | core | Vanilla recurrent network |
| `rtrl_rnn` | `RTRLRNN` | model | core | Simple RNN trained with exact RTRL (no backward pass through time) |
| `s4` | `S4` | model | core | Structured state-space sequence model (diagonal S4D variant, FFT convolution) |
| `sparse_attention` | `SparseAttentionTransformer` | model | core | Transformer with sparse attention: a local window plus every `stride`-th position |
| `ssm_attention_hybrid` | `SSMAttentionHybrid` | model | core | Hybrid of Mamba-style state-space blocks and attention layers |
| `tcn` | `TCN` | model | core | Temporal convolutional network (Bai et al., 2018): n_layers residual blocks of two dilated causal convolutions, dilation 1, 2, 4, ... so the receptive field grows exponentially |
| `transformer_decoder` | `TransformerDecoder` | model | core | Causal Transformer; use fit(tokens) with vocab_size for language modelling |
| `transformer_encoder` | `TransformerEncoder` | model | core | Transformer encoder: bidirectional self-attention with a mean-pooled readout over the sequence |
| `universal_transformer` | `UniversalTransformer` | model | core | Universal Transformer: one shared layer applied repeatedly (`n_steps`) |

## memory (11)

| Registry name | Class | Kind | Tier | Description |
|---|---|---|---|---|
| `associative_memory` | `AssociativeMemory` | tool | core | Hetero-associative memory (key -> value) with Hebbian outer-product storage, or pseudo-inverse storage (rule='pinv') which is exact for linearly independent keys |
| `bm25` | `BM25Index` | tool | core | Okapi BM25 ranking over a growing list of documents |
| `case_library` | `CaseLibrary` | tool | core | Episodic memory of solved problems |
| `content_addressable_memory` | `ContentAddressableMemory` | tool | core | Key-value store read by cosine similarity: top-k entries, softmax-weighted |
| `dnc` | `DifferentiableNeuralComputer` | model | core | Differentiable Neural Computer: external memory with usage-based allocation and a temporal link matrix |
| `hopfield` | `HopfieldNetwork` | tool | core | Classical Hopfield network: binary (+1/-1) patterns stored with the Hebbian rule and recalled by iterating sign(W x) |
| `kv_memory_network` | `KeyValueMemoryNetwork` | model | core | Like MemoryNetwork, but each row is [key (d_key dims) \| value]; the query row uses its first d_key dims |
| `memory_network` | `MemoryNetwork` | model | core | X is (n, S+1, d): S memory slots, then the query as the last row |
| `modern_hopfield` | `ModernHopfield` | tool | core | Modern (dense-associative) Hopfield network: retrieval is softmax attention over the stored patterns, xi <- X^T softmax(beta X xi) |
| `ntm` | `NeuralTuringMachine` | model | core | Neural Turing Machine: an LSTM controller with an external memory addressed by content and location |
| `vector_store` | `VectorStore` | tool | core | Cosine-similarity k-NN store |

## metric (7)

Few-shot: `predict(X, support=(X_support, y_support))` works on unseen classes.

| Registry name | Class | Kind | Tier | Description |
|---|---|---|---|---|
| `contrastive_embedding` | `ContrastiveEmbedding` | model | core | Supervised contrastive embedding (SupCon): samples of the same class are pulled together, others pushed apart. fit(X, y); transform(X); predict by nearest class centroid |
| `matching` | `MatchingNetwork` | model | core | Attention over the support set (cosine similarity) votes for each class |
| `prototypical` | `PrototypicalNetwork` | model | core | Classify by distance to class prototypes (mean embeddings); few-shot and one-shot (k_shot=1) learning of new classes via predict(X, support=...) |
| `relation` | `RelationNetwork` | model | core | A learned relation module scores each (query, prototype) pair |
| `siamese` | `Siamese` | model | core | Siamese network (shared encoder) trained with the contrastive loss on pairs |
| `triplet` | `TripletNetwork` | model | core | Triplet network: X is (n, 3, d) = (anchor, positive, negative) |
| `twin_tower` | `TwinTower` | model | core | Two separate encoders (e.g. query and item) trained so that matching pairs score highest among the batch (in-batch softmax) |

## graph (15)

Input: `Graph` / `Tree` containers (dense adjacency, so small and medium graphs).

| Registry name | Class | Kind | Tier | Description |
|---|---|---|---|---|
| `gat` | `GraphAttentionNetwork` | model | core | Graph Attention Network: learned attention weights over each node's neighbours |
| `gcn` | `GraphConvolutionalNetwork` | model | core | Graph Convolutional Network (Kipf & Welling): symmetric-normalised neighbourhood averaging |
| `ggnn` | `GatedGraphNetwork` | model | core | Gated graph neural network (GRU updates, weights shared over propagation steps) |
| `gin` | `GraphIsomorphismNetwork` | model | core | Graph Isomorphism Network: sum aggregation + MLP, as expressive as 1-WL |
| `graph_net_recurrent` | `RecurrentGraphNetwork` | model | core | Graph network with global state and recurrent (weight-shared) updates |
| `graph_transformer` | `GraphTransformer` | model | core | Graph Transformer: attention among all nodes of a graph, with edges adding a learned bias to the scores |
| `graphsage` | `GraphSAGE` | model | core | GraphSAGE with mean aggregation (separate self and neighbour weights) |
| `hypergraph` | `HypergraphNeuralNetwork` | model | core | Hypergraph convolution; pass Graph(..., incidence=H) or use neighbourhoods as hyperedges |
| `mpnn` | `MessagePassingNetwork` | model | core | Message-passing neural network with learned edge messages and a GRU node update |
| `pointer_generator` | `PointerGenerator` | model | core | Sequence-to-sequence over integer tokens with copying: fit(src, tgt), predict(src) |
| `pointer_network` | `PointerNetwork` | model | core | fit(X, y): X is (n, T, d) set/sequence elements, y is (n, T) the order to point at (e.g. argsort for sorting). predict returns pointer indices decoded without repeats |
| `program_graph` | `ProgramGraphNetwork` | model | core | Neural program-graph network: a gated GNN with a separate message matrix per edge type (syntax child, next-token, data flow, control flow, ... and their reverses) for graphs built from source code |
| `rgcn` | `RelationalGCN` | model | core | Relational GCN: separate weights per edge type (Graph.rel_adj) |
| `tree_lstm` | `TreeLSTM` | model | core | Tree-LSTM over tree-structured inputs |
| `tree_nn` | `TreeStructuredNetwork` | model | core | Recursive (tree-structured) neural network |

## unsupervised (11)

| Registry name | Class | Kind | Tier | Description |
|---|---|---|---|---|
| `autoencoder` | `Autoencoder` | model | core | Autoencoder: compresses inputs to a latent code and reconstructs them |
| `byol` | `BYOL` | model | core | BYOL-style bootstrap latent learning (no negative pairs) |
| `contrastive` | `Contrastive` | model | core | SimCLR-style contrastive learning with the InfoNCE / NT-Xent objective |
| `deep_clustering` | `DeepClustering` | model | core | Deep Embedded Clustering: autoencoder pretraining, k-means on the latent space, then refinement (`n_clusters`) |
| `denoising_ae` | `DenoisingAutoencoder` | model | core | Denoising autoencoder: reconstructs clean inputs from noise-corrupted ones (`noise_std`) |
| `energy_based` | `EnergyBasedModel` | model | core | Energy-based model of the data distribution. transform(X) returns the energy of each sample (low = likely); sample(n) draws samples by Langevin dynamics |
| `hebbian` | `HebbianLearner` | model | core | Unsupervised feature learner trained with a local learning rule |
| `latent_prediction` | `LatentPrediction` | model | core | JEPA-style latent prediction: predicts a slowly moving target encoder's embedding of the full input from a masked view |
| `masked` | `MaskedPrediction` | model | core | Masked prediction: hides random features (`mask_ratio`) and predicts them from the rest |
| `temporal_contrastive` | `TemporalContrastive` | model | core | Temporal contrastive / predictive representation learning on sequences (n, T, d) |
| `vae` | `VAE` | model | core | Variational autoencoder with a `beta`-weighted KL term; `sample()` draws new points |

## classical (4)

Pure NumPy; input: 2-D array `(n_samples, n_features)`.

| Registry name | Class | Kind | Tier | Description |
|---|---|---|---|---|
| `decision_tree` | `DecisionTree` | classical | core | CART tree: Gini impurity (classification) or squared error (regression), exhaustive best splits |
| `kmeans` | `KMeans` | classical | core | k-means with k-means++ seeding and several restarts |
| `naive_bayes` | `NaiveBayes` | classical | core | Gaussian naive Bayes |
| `random_forest` | `RandomForest` | classical | core | Bagged decision trees with random feature subsets (sqrt(d) for classification, d/3 for regression) |

## wrapper (2)

Each wraps another model: pass its registry name or class as the first argument.

| Registry name | Class | Kind | Tier | Description |
|---|---|---|---|---|
| `calibrated` | `Calibrated` | wrapper | core | Wraps a classifier and corrects its probabilities on validation rows: a prior-shift correction (the validation class frequencies against the training ones) and temperature scaling, both fitted after the model is trained and never on the training rows |
| `seed_ensemble` | `SeedEnsemble` | wrapper | core | Trains ``n`` copies of a model that differ only in their random seed and averages their predictions |

## agent (17)

| Registry name | Class | Kind | Tier | Description |
|---|---|---|---|---|
| `a2c` | `A2C` | agent | research | Advantage actor-critic: n-step rollouts, GAE advantages, entropy bonus |
| `actor_critic` | `ActorCritic` | agent | research | One-step online actor-critic: the critic's TD error is the actor's learning signal |
| `double_dqn` | `DoubleDQN` | agent | research | DQN with double Q-learning targets |
| `dqn` | `DQN` | agent | research | Deep Q-Network (replay + target network) |
| `dueling_dqn` | `DuelingDQN` | agent | research | DQN with a dueling value/advantage head |
| `dyna_q` | `DynaQ` | agent | research | Dyna-Q: Q-learning plus `planning_steps` simulated updates per real step, replayed from a learned model of the environment (model-based RL, tabular) |
| `expected_sarsa` | `ExpectedSARSA` | agent | research | Tabular Expected SARSA: updates towards the expected value under an epsilon-greedy policy |
| `model_based_mpc` | `ModelBasedMPC` | agent | research | Learns a neural dynamics + reward model from experience and plans with random-shooting model-predictive control (re-planning at every step) |
| `monte_carlo` | `MonteCarloControl` | agent | research | First-visit Monte Carlo control with an epsilon-soft policy |
| `ppo` | `PPO` | agent | research | Proximal Policy Optimization with the clipped surrogate objective |
| `prioritized_dqn` | `PrioritizedDQN` | agent | research | DQN with prioritized experience replay |
| `q_learning` | `QLearning` | agent | research | Tabular Q-learning (off-policy temporal-difference control) |
| `reinforce` | `REINFORCE` | agent | research | Monte Carlo policy gradient with a mean-return baseline (discrete or continuous actions) |
| `sac` | `SAC` | agent | research | Soft Actor-Critic for continuous actions: squashed-Gaussian policy, twin critics, target networks and an automatically tuned entropy temperature |
| `sarsa` | `SARSA` | agent | research | Tabular SARSA (on-policy temporal-difference control) |
| `sarsa_lambda` | `SARSALambda` | agent | research | SARSA(lambda) with accumulating eligibility traces |
| `trpo` | `TRPO` | agent | research | Trust Region Policy Optimization: natural-gradient step (conjugate gradient with Fisher-vector products) sized to a KL limit, followed by a backtracking line search |

## bandit (4)

| Registry name | Class | Kind | Tier | Description |
|---|---|---|---|---|
| `epsilon_greedy` | `EpsilonGreedyBandit` | agent | research | Epsilon-greedy multi-armed bandit |
| `linucb` | `LinUCB` | agent | research | Contextual bandit with a linear reward model per arm (disjoint LinUCB) |
| `thompson` | `ThompsonBandit` | agent | research | Beta-Bernoulli Thompson sampling (rewards in [0, 1]) |
| `ucb1` | `UCB1` | agent | research | UCB1 multi-armed bandit (upper-confidence-bound exploration) |

## search (3)

| Registry name | Class | Kind | Tier | Description |
|---|---|---|---|---|
| `genetic_algorithm` | `GeneticAlgorithm` | tool | extensions | Genetic algorithm over a list of typed genes |
| `simulated_annealing` | `SimulatedAnnealing` | tool | extensions | Simulated annealing (minimises energy). neighbor(state, rng) -> new state |
| `successive_halving` | `SuccessiveHalving` | tool | extensions | Successive halving: evaluate many configurations cheaply, keep the best 1/eta, give the survivors eta times more budget, repeat. sampler(rng) -> config; evaluate(config, budget) -> score (higher is better), where budget could be epochs, data size, or search depth |

## symbolic (2)

| Registry name | Class | Kind | Tier | Description |
|---|---|---|---|---|
| `datalog` | `Datalog` | tool | extensions | Bottom-up (forward-chaining) evaluation of Horn rules to a fixed point |
| `enumerative_synthesis` | `EnumerativeSynthesizer` | tool | extensions | Bottom-up enumerative synthesis of an integer expression from input/output examples |

## cognition (4)

| Registry name | Class | Kind | Tier | Description |
|---|---|---|---|---|
| `interleaved_practice` | `InterleavedPractice` | tool | extensions | Orders practice items from several topics. 'blocked' finishes one topic at a time; 'interleaved' mixes topics at random while avoiding runs longer than max_run (when other topics remain) |
| `metacognitive_monitor` | `MetacognitiveMonitor` | tool | extensions | Tracks (confidence, correct) pairs to measure calibration and to choose an abstention threshold (selective prediction): answer only when confidence is high enough to reach a target accuracy |
| `revision_loop` | `RevisionLoop` | tool | extensions | Predict -> act -> observe -> revise. propose(task, attempts) returns a candidate given the earlier attempts and their feedback (so it can re-plan instead of repeating itself); verify(candidate) returns (ok, feedback) |
| `spaced_repetition` | `SM2Scheduler` | tool | extensions | SuperMemo-2 spaced repetition. review(item, quality 0-5, day) schedules the next review; quality < 3 resets the item. due(day) lists items to practise |

## codegen (3)

| Registry name | Class | Kind | Tier | Description |
|---|---|---|---|---|
| `bpe_tokenizer` | `BPETokenizer` | tool | extensions | Byte-level byte-pair-encoding tokenizer with code-aware pre-splitting (identifiers, numbers, whitespace, punctuation) |
| `grammar_generator` | `GrammarGenerator` | tool | extensions | Generate programs by choosing grammar productions |
| `template_filler` | `TemplateFiller` | tool | extensions | Slot-based code construction: a template with {{slots}} is completed from candidate fragments |

## experiment (1)

| Registry name | Class | Kind | Tier | Description |
|---|---|---|---|---|
| `random_architecture` | `RandomArchitectureGenerator` | tool | extensions | Randomly assembles module graphs. connectivity: 'erdos_renyi' (each valid forward edge with probability p), 'small_world' (ring-like local edges with random rewiring) or 'sparse' (few edges) |
<!-- registry-table:end -->

Build by name with `sc.create("kan", hidden=(16,))`; filter with `sc.available("sequence")`.

## Detector presets (not in the registry)

The table above lists only what `sc.create` can build. Object detection has two separate presets with their own
`fit`, `predict` and `evaluate`. They are not counted in the totals above. See [Detectors](integrations/detectors.md).

| Preset | Description | Extra requirements |
|---|---|---|
| `sc.detectors.DINO` | DINOv2 backbone, frozen or fine-tuned, with a small centre-point head | `saturncube[opencv]`; downloads DINOv2 |
| `sc.detectors.YOLO` | YOLOv8n through Ultralytics | `saturncube[opencv]` and `ultralytics` (AGPL-3.0) |

## How much is verified

Being listed here does not mean a model has been checked against a reference or tried on large data. A few core modules
and the composition path are; see [Verification](VERIFICATION.md). The integration helpers, such as `sc.rust` and
`sc.docker`, are not models: see [Rust and deployment](integrations/rust-and-deployment.md).
