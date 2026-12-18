# API reference

Every public name exported by `saturncube`, with its signature and its own docstring. Generated from the source by `python scripts/make_api_docs.py`; do not edit it by hand.

## Classes

### `A2C(n_steps=16, lam=0.95, entropy_coef=0.01, value_coef=0.5, lr=0.003, **kw)`

Advantage actor-critic: n-step rollouts, GAE advantages, entropy bonus.

### `ActorCritic(lr=0.003, **kw)`

One-step online actor-critic: the critic's TD error is the actor's learning signal.

### `Architecture(blocks, hidden=32, readout='last', vocab_size=None, validate=True, adapt=True, **kw)`

Stack sequence blocks (RNNs, state-space models, convolutions, attention, ...) into one model. Blocks are
registry names, classes, (name, options) pairs or functions hidden -> nn.Module, e.g. blocks=["mamba",
("transformer_encoder", {"n_heads": 4}), "gru"]. With validate=True the stack is dry-run at construction to
record shapes and test causality, and mistakes (unknown block, width mismatch, per-step output from a block that
pools, next-token training with a non-causal block) raise at once with the block named.

### `ArchitectureSpec(seed: 'int', modules: 'dict', edges: 'list' = <factory>, parent: 'str' = None) -> None`

An architecture as a graph: modules are nodes, data flows along edges.

### `AssociativeMemory(rule='hebb')`

Hetero-associative memory (key -> value) with Hebbian outer-product storage, or
pseudo-inverse storage (rule='pinv') which is exact for linearly independent keys.

### `AutoResult(model: 'object', prepared: 'Prepared', metrics: 'dict', model_name: 'str') -> None`

AutoResult(model: 'object', prepared: 'Prepared', metrics: 'dict', model_name: 'str')

### `Autoencoder(noise_std=0.0, **kw)`

Autoencoder: compresses inputs to a latent code and reconstructs them.

### `BM25Index(k1=1.5, b=0.75)`

Okapi BM25 ranking over a growing list of documents.

### `BPETokenizer(num_merges=200, special_tokens=())`

Byte-level byte-pair-encoding tokenizer with code-aware pre-splitting (identifiers, numbers,
whitespace, punctuation). Any text round-trips exactly because every byte is in the base vocabulary.

special_tokens (for example ["<pad>", "<bos>", "<eos>"]) get ids after all the merges: 256 + len(merges) + position, so train()
before reading the ids. encode(..., bos=True, eos=True) adds them; the text itself is always encoded as plain text, so a "<eos>" typed
in the text is NOT turned into the special token unless you pass allow_special=True. save()/load() use JSON (no pickle).

### `BYOL(proj_dim=16, tau=0.99, noise_std=0.3, drop_p=0.2, **kw)`

BYOL-style bootstrap latent learning (no negative pairs).

### `BaseModel(*args, **kwargs)`

One interface for every model: fit / predict / evaluate / save / module.

Subclasses implement build(d_in, d_out) -> nn.Module. Models that are not
trained by gradient descent (e.g. ELM) override _fit().

### `BenchmarkResult(task, metric, seeds, labels, baselines, scores, fit_seconds, errors, splits, grouped, n_groups, shape, notes, majority_share=None, *, run_units=None, walk=None, predictions=None)`

What sc.benchmark returns. print(result) shows the table; the raw numbers are kept per run.

A run is one model fitted on one split with one seed. Runs are grouped into units: a seed for random and grouped
splits, a fold for walk-forward (the seeds inside a fold are averaged first). The table's mean ± std is over units.

Attributes: task, metric, seeds, scores {label: {metric: array per run, NaN where a run failed or the model has no
predict_proba}}, fit_seconds {label: array}, errors {label: [(seed, message)]}, baselines (labels), splits
{seed (or fold index for walk-forward): {"train", "val", "test"} row indices}, grouped (bool), notes (list of str),
run_units, walk (walk-forward settings or None), predictions {label: [{"y", "proba", "classes"} per run]}.
Methods: to_rows(), to_dataframe(), fold_table() (walk-forward), reliability(label).

### `BernoulliBandit(probs, seed=None)`

(no docstring)

### `BidirectionalGRU(hidden=32, layers=1, **kw)`

Bidirectional GRU.

### `BidirectionalLSTM(hidden=32, layers=1, **kw)`

Bidirectional LSTM.

### `BidirectionalRNN(hidden=32, layers=1, **kw)`

Bidirectional vanilla recurrent network.

### `CNN(width=16, stages=3, blocks_per_stage=1, dropout=0.0, channels_last=False, **kw)`

Compact ResNet-style convolutional network for image classification or regression.

    model = CNN(width=16, stages=3).fit(X_train, y_train)     # X: (n, C, H, W) or (n, H, W)
    model.predict(X_test); model.evaluate(X_test, y_test)

Inputs are standardised per channel using the training statistics.

### `CNN1D(hidden=32, n_layers=3, kernel_size=5, dropout=0.0, readout='mean', **kw)`

1-D convolutional network over time: n_layers residual convolution blocks (kernel_size), then global pooling
(readout 'mean' by default, or 'max'). Looks at both sides of every step, so it finds a pattern wherever it occurs
but cannot do next-token prediction (that would leak the answer); use tcn for that.

### `CNNNet(in_channels, d_out, width=16, stages=3, blocks_per_stage=1, dropout=0.0)`

Stem convolution, `stages` residual stages (channels double and resolution halves after the first),
global average pooling and a linear head. Works for any image size that survives the downsampling.

### `Calibrated(base='mlp', *, prior=True, temperature=True, val_split=0.2, **model_kwargs)`

Wraps a classifier and corrects its probabilities on validation rows: a prior-shift correction (the validation
class frequencies against the training ones) and temperature scaling, both fitted after the model is trained and
never on the training rows.

base          registry name or class of the model to wrap (a SeedEnsemble works too); model_kwargs go to its
              constructor (seed= included).
prior         apply PriorShift; temperature: apply TemperatureScaler. Both default on.
val_split     used only when fit() gets no val_data: that stratified share of the rows is held out.
fit(X, y, val_data=(Xv, yv)) trains on X, y (the model also gets val_data for early stopping if its fit() takes
it) and fits the corrections on val_data, which should come from the period just before deployment. If the model
was trained with class_weight, the weighting is taken into account when estimating its effective training prior.

### `CaseLibrary(capacity=None, policy='least_useful', dim=256)`

Episodic memory of solved problems. Each case stores the question, concepts, source code and
the compile/test outcome. retrieve() fuses keyword (BM25) and vector rankings (reciprocal rank fusion)
with concept overlap, so a solution can be found by what a problem *needs*, not only by similar words.
When over capacity, a forgetting policy ('least_useful', 'lru' or 'fifo') evicts cases; consolidate()
merges near-duplicates.

### `ContentAddressableMemory(temperature=0.05)`

Key-value store read by cosine similarity: top-k entries, softmax-weighted.

### `ContinuousTimeRNN(hidden=32, dt=0.2, substeps=2, **kw)`

Continuous-time RNN integrated with Euler steps (`dt`, `substeps`).

### `Contrastive(proj_dim=16, temperature=0.5, noise_std=0.3, drop_p=0.2, **kw)`

SimCLR-style contrastive learning with the InfoNCE / NT-Xent objective.

### `ContrastiveEmbedding(temperature=0.2, **kw)`

Supervised contrastive embedding (SupCon): samples of the same class are pulled
together, others pushed apart. fit(X, y); transform(X); predict by nearest class centroid.

### `ContrastiveHebbian(**kw)`

Contrastive Hebbian Learning: clamped-phase minus free-phase Hebbian statistics.

### `DQN(double=None, dueling=None, prioritized=None, buffer_size=20000, batch_size=64, eps_start=1.0, eps_end=0.05, eps_decay_steps=1500, target_update=100, learning_starts=200, lr=0.001, **kw)`

Deep Q-Network (replay + target network). Flags: double=True (Double DQN: online net
selects, target net evaluates), dueling=True (Dueling DQN), prioritized=True (PER).

### `Datalog()`

Bottom-up (forward-chaining) evaluation of Horn rules to a fixed point. Facts and atoms are
tuples (predicate, arg, ...). In rules, arguments starting with an upper-case letter are variables.

### `Dataset(columns, target=None, source='memory', notes=None)`

A raw table with inferred column types. See the module docstring for the workflow.

### `DecisionTree(max_depth=8, min_samples_leaf=1, max_features=None, task='auto', seed=None)`

CART tree: Gini impurity (classification) or squared error (regression), exhaustive best splits.

### `DeepClustering(n_clusters=3, latent_dim=4, hidden=(32,), pretrain_epochs=40, **kw)`

Deep Embedded Clustering: autoencoder pretraining, k-means on the latent space, then refinement (`n_clusters`).

### `DeepEquilibrium(state_dim=64, max_iter=50, tol=0.0001, kappa=0.9, **kw)`

Deep Equilibrium Model with implicit-function-theorem backward pass.

### `DeepFeedforward(hidden=(256, 256, 256, 256, 256, 256), activation='relu', dropout=0.1, batch_norm=True, **kw)`

Deep feedforward net: an MLP with deeper defaults, batch norm and dropout.

### `DenoisingAutoencoder(noise_std=0.3, **kw)`

Denoising autoencoder: reconstructs clean inputs from noise-corrupted ones (`noise_std`).

### `DenseNet(growth=32, depth=4, init_width=64, activation='relu', **kw)`

Densely connected MLP: every layer receives all earlier features.

### `DifferentiableNeuralComputer(hidden=64, n_slots=16, slot_size=8, n_reads=2, **kw)`

Differentiable Neural Computer: external memory with usage-based allocation and a temporal link matrix.

### `DirectFeedbackAlignment(hidden=(128, 64), activation='tanh', **kw)`

MLP trained with Direct Feedback Alignment (output error sent to every hidden layer).

### `Distillation(teacher, T=2.0, alpha=1.0)`

Adds alpha * T^2 * KL(teacher || student) (classification) or alpha * MSE (regression).

### `DoubleDQN(double=None, dueling=None, prioritized=None, buffer_size=20000, batch_size=64, eps_start=1.0, eps_end=0.05, eps_decay_steps=1500, target_update=100, learning_starts=200, lr=0.001, **kw)`

DQN with double Q-learning targets.

### `DuelingDQN(double=None, dueling=None, prioritized=None, buffer_size=20000, batch_size=64, eps_start=1.0, eps_end=0.05, eps_decay_steps=1500, target_update=100, learning_starts=200, lr=0.001, **kw)`

DQN with a dueling value/advantage head.

### `DynaQ(planning_steps=10, **kw)`

Dyna-Q: Q-learning plus `planning_steps` simulated updates per real step, replayed from
a learned model of the environment (model-based RL, tabular).

### `EWC(lam=100.0, n_samples=500)`

Elastic Weight Consolidation: quadratic penalty on weights that were important
(large diagonal Fisher information) for earlier tasks.

### `EchoStateNetwork(n_reservoir=200, spectral_radius=0.9, leak=1.0, input_scale=1.0, density=0.1, ridge=0.001, **kw)`

Echo state network: fixed random recurrent reservoir, ridge-regression readout.

### `ElmanNetwork(hidden=32, layers=1, **kw)`

Elman network: the classic simple recurrent net (hidden state fed back as context).

### `EncoderDecoderTransformer(vocab_size, hidden=32, n_layers=2, n_heads=4, **kw)`

Sequence-to-sequence Transformer over integer tokens: fit(src, tgt), predict(src).

### `EnergyBasedModel(hidden=(64, 64), langevin_steps=20, step_size=0.1, noise=0.02, **kw)`

Energy-based model of the data distribution. transform(X) returns the energy of each
sample (low = likely); sample(n) draws samples by Langevin dynamics.

### `EnumerativeSynthesizer(variables, constants=(0, 1, 2), ops=('+', '-', '*', '<', '=='), use_ite=True, max_size=9)`

Bottom-up enumerative synthesis of an integer expression from input/output examples.
Expressions are built by increasing size; two expressions with identical outputs on the
examples are treated as equivalent (only the smallest is kept), which keeps the search small.

### `EpsilonGreedyBandit(n_arms, epsilon=0.1, seed=None)`

Epsilon-greedy multi-armed bandit.

### `EquilibriumPropagation(hidden=(32,), beta=0.5, mode='ep', T_free=30, T_nudge=12, **kw)`

Equilibrium Propagation (Scellier & Bengio, 2017): a free phase, then a weakly
nudged phase; the weight update is the contrast of the two equilibria divided by beta.
Set mode='chl' for Contrastive Hebbian Learning (output fully clamped, no division).

### `ExecutionError`

Common base class for all non-exit exceptions.

### `ExpectedSARSA(alpha=0.1, gamma=0.99, epsilon=0.3, epsilon_decay=0.995, epsilon_min=0.02, seed=None)`

Tabular Expected SARSA: updates towards the expected value under an epsilon-greedy policy.

### `ExtremeLearningMachine(n_hidden=512, activation='tanh', ridge=0.001, **kw)`

Random frozen hidden layer; readout solved by ridge regression (no epochs).

### `FeedbackAlignment(hidden=(128, 64), activation='tanh', **kw)`

MLP trained with Feedback Alignment (random fixed backward weights).

### `ForwardGradient(hidden=(32,), activation='tanh', n_tangents=4, **kw)`

Forward-mode differentiation: the gradient is estimated from a single forward pass
with a random tangent, g = (dL . v) v (Baydin et al., 2022). No backward pass at all.
The estimate is unbiased but noisy, so small networks and several tangents work best.

### `GRU(hidden=32, layers=1, **kw)`

Gated recurrent unit network.

### `GatedGraphNetwork(n_layers=1, **kw)`

Gated graph neural network (GRU updates, weights shared over propagation steps).

### `GatedMixtureOfExperts(n_experts=8, expert_hidden=(64,), top_k=2, aux_coef=0.01, activation='relu', **kw)`

Sparsely-gated MoE: noisy top-k routing plus a load-balancing loss.

### `GaussianTasks(d=8, n_way=3, spread=3.0, seed=None)`

n_way classification tasks: random class centres, labels shuffled per task.

### `GenerativeReplay(latent_dim=4, hidden=(32,), epochs=80, n_replay=None)`

After each task a small VAE learns that task's inputs. Later tasks mix in generated
samples, labelled by the model snapshot taken right after the VAE's own task, so no old
data needs to be stored.

### `GeneticAlgorithm(fitness, gene_space, pop_size=60, generations=100, crossover_rate=0.8, mutation_rate=None, elite=2, tournament=3, maximize=True, seed=None)`

Genetic algorithm over a list of typed genes.

gene_space entries: ("float", lo, hi), ("int", lo, hi) or ("choice", [options...]).
fitness(genome_list) -> float. Tournament selection, uniform crossover, per-gene mutation, elitism.

### `GrammarGenerator(grammar, start='<func>')`

Generate programs by choosing grammar productions. A grammar maps '<nonterminal>' to productions;
a production is a list of pieces (nonterminals like '<expr>' or literal text), optionally given as
(weight, pieces). Because only valid productions are ever chosen, the output is syntactically valid
by construction. Pass `chooser(nonterminal, productions, depth) -> index` to steer generation
(neural-guided or search-guided generation).

### `Graph(x: 'np.ndarray', adj: 'np.ndarray', rel_adj: 'Optional[np.ndarray]' = None, incidence: 'Optional[np.ndarray]' = None) -> None`

Graph(x: 'np.ndarray', adj: 'np.ndarray', rel_adj: 'Optional[np.ndarray]' = None, incidence: 'Optional[np.ndarray]' = None)

### `GraphAttentionNetwork(hidden=32, n_layers=2, pool='sum', heads=2, steps=3, **kw)`

Graph Attention Network: learned attention weights over each node's neighbours.

### `GraphConvolutionalNetwork(hidden=32, n_layers=2, pool='sum', heads=2, steps=3, **kw)`

Graph Convolutional Network (Kipf & Welling): symmetric-normalised neighbourhood averaging.

### `GraphIsomorphismNetwork(hidden=32, n_layers=2, pool='sum', heads=2, steps=3, **kw)`

Graph Isomorphism Network: sum aggregation + MLP, as expressive as 1-WL.

### `GraphSAGE(hidden=32, n_layers=2, pool='sum', heads=2, steps=3, **kw)`

GraphSAGE with mean aggregation (separate self and neighbour weights).

### `GraphTransformer(hidden=32, n_layers=2, pool='sum', heads=2, steps=3, **kw)`

Graph Transformer: attention among all nodes of a graph, with edges adding a learned bias to the scores.

### `GridWorld(size=4, max_steps=60)`

size x size grid, start top-left, goal bottom-right. Reward +1 at the goal, -0.01 per step.
States are integers; actions are 0=up, 1=down, 2=left, 3=right.

### `GroupedQueryTransformer(hidden=32, n_layers=2, n_heads=4, n_kv_heads=None, window=None, stride=None, causal=None, dropout=0.0, pos='sinusoid', norm='layernorm', ff='gelu', flex=False, **kw)`

Transformer with grouped-query attention: query heads share `n_kv_heads` key/value heads (2 by default).

### `HashingEmbedder(dim=256, bigrams=True)`

Text -> unit vector by feature hashing of word unigrams and bigrams (no training needed).

### `HebbianLearner(rule='oja', n_components=4, **kw)`

Unsupervised feature learner trained with a local learning rule.

### `Highway(width=128, depth=4, activation='relu', **kw)`

Highway network: learned gates mix transformed and carried features.

### `HopfieldNetwork(seed=None)`

Classical Hopfield network: binary (+1/-1) patterns stored with the Hebbian rule and
recalled by iterating sign(W x). Reliable capacity is about 0.14 * n_units.

### `HypergraphNeuralNetwork(hidden=32, n_layers=2, pool='sum', heads=2, steps=3, **kw)`

Hypergraph convolution; pass Graph(..., incidence=H) or use neighbourhoods as hyperedges.

### `Hypernetwork(target_hidden=16, hyper_hidden=64, width=64, activation='relu', **kw)`

A hypernetwork generates a per-sample layer; an ordinary head reads it out.

### `ImplicitNetwork(state_dim=64, iterations=30, kappa=0.9, **kw)`

Implicit network: output defined by an equilibrium z = relu(Az + Bx).

### `IntGen(lo, hi)`

(no docstring)

### `InterleavedPractice(mode='interleaved', max_run=1, seed=None)`

Orders practice items from several topics. 'blocked' finishes one topic at a time; 'interleaved'
mixes topics at random while avoiding runs longer than max_run (when other topics remain).

### `JordanNetwork(hidden=32, readout='last', vocab_size=None, tbptt=None, tie_embeddings=False, **kw)`

Jordan network: the previous output, not the hidden state, is fed back.

### `KAN(hidden=(16,), grid_size=5, spline_order=3, grid_range=(-3.0, 3.0), **kw)`

Kolmogorov-Arnold Network with B-spline edge functions.

### `KMeans(n_clusters=3, n_init=5, max_iter=100, seed=None)`

k-means with k-means++ seeding and several restarts.

### `KeyValueMemoryNetwork(d_key, hidden=32, hops=2, **kw)`

Like MemoryNetwork, but each row is [key (d_key dims) | value]; the query row uses
its first d_key dims.

### `LAMB(params, lr=0.003, betas=(0.9, 0.999), eps=1e-06, weight_decay=0.0)`

LAMB (You et al., 2020): Adam update rescaled per tensor by ||w|| / ||update||.

### `LIFLayer(d_in, d_out, beta=0.9, threshold=1.0, slope=10.0)`

Leaky integrate-and-fire neurons: mem <- beta * mem + W x; spike when mem crosses the threshold;
soft reset (the threshold is subtracted after a spike). Input and output are (T, B, features).

### `LSTM(hidden=32, layers=1, **kw)`

Long short-term memory network.

### `LatentPrediction(mask_ratio=0.4, tau=0.99, **kw)`

JEPA-style latent prediction: predicts a slowly moving target encoder's embedding of the full input from a masked view.

### `LearnedRewardEnv(env, reward_model)`

Replace an environment's reward with a learned reward model (applied to the next observation).

### `LinUCB(n_arms, n_features, alpha=1.0, seed=None)`

Contextual bandit with a linear reward model per arm (disjoint LinUCB).

### `LinearAttention(d, n_heads=4, causal=False, chunk=64)`

Linear attention (Katharopoulos et al.): softmax replaced by a positive feature map,
so cost is linear in sequence length. causal=True keeps running sums and is computed in chunks of `chunk`
positions: inside a chunk with a small (chunk x chunk) product, across chunks with a running (head x head) state.
Memory is O(chunk^2 + head^2) per step of the scan instead of O(T * head^2), and the state can be carried:
forward(x, state=state, return_state=True) and step(x, state) process new tokens without recomputing the prefix
(the state is the pair (S, z) of running sums; None starts from empty).

Measured on one CPU core (1 row, width 64, 4 heads, forward + backward): T=4096 0.13 s / +25 MB, 8192 0.28 s / +27 MB,
16384 1.05 s / +53 MB, 32768 4.14 s / +79 MB peak over the base process. Activations still grow linearly with T and
there is no fused kernel, but 32K steps run.

### `LinearAttentionTransformer(hidden=32, n_layers=2, n_heads=4, n_kv_heads=None, window=None, stride=None, causal=None, dropout=0.0, pos='sinusoid', norm='layernorm', ff='gelu', flex=False, **kw)`

Transformer with linear attention (positive feature map instead of softmax), linear in sequence length.

### `Lion(params, lr=0.0003, betas=(0.9, 0.99), weight_decay=0.0)`

Lion (Chen et al., 2023): sign of an interpolated momentum, decoupled weight decay.

### `LiquidStateMachine(n_reservoir=400, spectral_radius=1.0, input_scale=3.0, ridge=1.0, **kw)`

Liquid state machine: spiking (LIF) reservoir + ridge readout.

### `ListGen(elem, max_len=8)`

(no docstring)

### `LocalAttentionTransformer(window=3, **kw)`

Transformer whose attention is restricted to a local window (`window`).

### `LocalErrorLearning(hidden=(64, 32), activation='relu', **kw)`

Local-gradient learning: every hidden layer has its own small classifier and is
trained on its own loss only; nothing is backpropagated between layers.

### `LwF(alpha=1.0, T=2.0)`

Learning without Forgetting: keep the new model's outputs on new data close to a
frozen snapshot of the previous model (needs a fixed output head: pass classes=).

### `MAML(model, inner_lr=0.02, inner_steps=3, meta_lr=0.001, first_order=False)`

Model-Agnostic Meta-Learning (Finn et al., 2017). first_order=True drops the
second-order terms (FOMAML).

### `MLP(hidden=(128, 64), activation='relu', dropout=0.0, batch_norm=False, **kw)`

Multilayer perceptron.

### `Mamba(hidden=32, n_layers=2, state_dim=8, **kw)`

Mamba-style selective state-space model.

### `MaskedPrediction(mask_ratio=0.3, **kw)`

Masked prediction: hides random features (`mask_ratio`) and predicts them from the rest.

### `MatchingNetwork(latent_dim=16, hidden=(64,), activation='relu', n_way=None, k_shot=5, n_query=5, episodes_per_epoch=20, support_per_class=20, **kw)`

Attention over the support set (cosine similarity) votes for each class.

### `MaxEntIRL(gamma=0.95, horizon=20, lr=0.2, iterations=300, l2=0.001)`

Maximum-entropy inverse RL (Ziebart et al., 2008) with a per-state reward: finds the
reward under which the expert's state-visitation frequencies are most likely. Needs the
environment's transition tensor (env.transitions()) and expert state trajectories.

### `MemoryAugmentedTransformer(n_memory=8, **kw)`

Memory-augmented Transformer: learned memory slots (`n_memory`) take part in attention. After fit, write_memory(X)
stores the slots updated by X on the model, so later predictions read them; reset_memory() goes back to the
learned ones (the written memory lives in the session only, not in save files).

### `MemoryNetwork(hidden=32, hops=2, **kw)`

X is (n, S+1, d): S memory slots, then the query as the last row.

### `MessagePassingNetwork(hidden=32, n_layers=2, pool='sum', heads=2, steps=3, **kw)`

Message-passing neural network with learned edge messages and a GRU node update.

### `MetacognitiveMonitor()`

Tracks (confidence, correct) pairs to measure calibration and to choose an abstention threshold
(selective prediction): answer only when confidence is high enough to reach a target accuracy.

### `MixtureOfExperts(n_experts=4, expert_hidden=(64,), top_k=None, activation='relu', **kw)`

Mixture of experts with a softmax router (dense by default, optional top_k).

### `ModelBasedMPC(horizon=8, n_candidates=300, model_epochs=40, random_episodes=8, iterations=5, episodes_per_iter=3, lr=0.002, project=None, **kw)`

Learns a neural dynamics + reward model from experience and plans with random-shooting
model-predictive control (re-planning at every step). Works for discrete and continuous
actions.

### `ModernHopfield(beta=16.0)`

Modern (dense-associative) Hopfield network: retrieval is softmax attention over the
stored patterns, xi <- X^T softmax(beta X xi). Capacity grows exponentially in dimension.

### `MonteCarloControl(alpha=0.1, gamma=0.99, epsilon=0.3, epsilon_decay=0.995, epsilon_min=0.02, seed=None)`

First-visit Monte Carlo control with an epsilon-soft policy.

### `MultiHeadAttention(d, n_heads=4, n_kv_heads=None)`

Multi-head (n_kv_heads=n_heads), multi-query (1) or grouped-query (1 < g < heads)
attention. Pass `context` for cross-attention.

### `MultiQueryTransformer(hidden=32, n_layers=2, n_heads=4, n_kv_heads=None, window=None, stride=None, causal=None, dropout=0.0, pos='sinusoid', norm='layernorm', ff='gelu', flex=False, **kw)`

Transformer with multi-query attention: all query heads share one key/value head.

### `NaiveBayes(var_smoothing=1e-09)`

Gaussian naive Bayes.

### `NeuralStateSpace(hidden=32, state_dim=32, **kw)`

Neural state-space model: stable latent linear dynamics with a nonlinear emission network.

### `NeuralTuringMachine(hidden=64, n_slots=16, slot_size=8, **kw)`

Neural Turing Machine: an LSTM controller with an external memory addressed by content and location.

### `OneHotObs(env)`

Present an integer-state environment (e.g. GridWorld) as one-hot float vectors.

### `PPO(n_steps=256, epochs=4, minibatch=64, clip=0.2, lam=0.95, entropy_coef=0.01, lr=0.003, **kw)`

Proximal Policy Optimization with the clipped surrogate objective.

### `ParseError`

Source code is invalid, or uses constructs outside the allowed subset.

### `Perceiver(n_latents=8, **kw)`

Perceiver: a small latent array (`n_latents`) cross-attends to the input.

### `Pipeline(kind: 'str', preprocessor: 'Optional[TabularPreprocessor]', task: 'Optional[str]' = None, target: 'Optional[str]' = None, classes: 'Optional[list]' = None, target_mean: 'float' = 0.0, target_std: 'float' = 1.0, scale_target: 'bool' = False, window: 'Optional[int]' = None, image_shape: 'Optional[tuple]' = None, pixel_scale: 'Optional[dict]' = None, pixel_columns: 'Optional[list]' = None) -> None`

Everything needed to turn new raw data into model input, and predictions back into labels.

### `PlasticRNN(hidden=32, readout='last', vocab_size=None, tbptt=None, tie_embeddings=False, **kw)`

Differentiable plasticity: an RNN with learned Hebbian fast weights.

### `PointMass(max_steps=30, seed=None)`

Continuous control: push a point mass at x to the origin. obs = (x, v), action in [-1, 1].
Reward = -x^2 - 0.01 a^2 per step.

### `PointerGenerator(vocab_size, hidden=64, **kw)`

Sequence-to-sequence over integer tokens with copying: fit(src, tgt), predict(src).

### `PointerNetwork(hidden=64, **kw)`

fit(X, y): X is (n, T, d) set/sequence elements, y is (n, T) the order to point at
(e.g. argsort for sorting). predict returns pointer indices decoded without repeats.

### `PotentialShaping(env, potential, gamma=0.99)`

Reward shaping that keeps the optimal policy: r' = r + gamma*phi(s') - phi(s).

### `PredictiveCoding(hidden=(32,), activation='tanh', inference_steps=25, inference_lr=0.15, **kw)`

Predictive-coding network (hierarchical when it has several hidden layers). Each layer
predicts the one below it; the output is clamped to the target, hidden states relax to
reduce local prediction errors, and weights update from local error x activity products.

### `PreferenceRewardModel(hidden=(32, 32), lr=0.003, epochs=150, seed=None)`

Learn a reward function from pairwise comparisons of trajectory segments (Bradley-Terry
model, as in RLHF): P(A preferred over B) = sigmoid(R(A) - R(B)), R(segment) = sum of
per-step rewards. Segments are arrays of shape (n, T, feature_dim).

### `Prepared(X_train: 'np.ndarray', X_val: 'Optional[np.ndarray]', X_test: 'Optional[np.ndarray]', y_train: 'Optional[np.ndarray]', y_val: 'Optional[np.ndarray]', y_test: 'Optional[np.ndarray]', pipeline: 'Pipeline', feature_names: 'list', text_report: 'Report', kind: 'str' = 'tabular') -> None`

Prepared(X_train: 'np.ndarray', X_val: 'Optional[np.ndarray]', X_test: 'Optional[np.ndarray]', y_train: 'Optional[np.ndarray]', y_val: 'Optional[np.ndarray]', y_test: 'Optional[np.ndarray]', pipeline: 'Pipeline', feature_names: 'list', text_report: 'Report', kind: 'str' = 'tabular')

### `PriorShift(source_prior=None, target_prior=None, smoothing=1.0)`

Corrects probabilities for a change in class frequencies between training and deployment:
p'(c|x) is proportional to p(c|x) * target_prior[c] / source_prior[c].

fit(y_source, y_target) estimates both priors from labels: y_source are the labels the model was trained on,
y_target the labels of a recent validation period. ``smoothing`` adds that many pseudo-counts per class so a class
that is missing in one period does not zero out its probability. Give source_prior / target_prior to set them
directly (one value per class, in the order of the probability columns).

### `PrioritizedDQN(double=None, dueling=None, prioritized=None, buffer_size=20000, batch_size=64, eps_start=1.0, eps_end=0.05, eps_decay_steps=1500, target_update=100, learning_starts=200, lr=0.001, **kw)`

DQN with prioritized experience replay.

### `ProductKeyMemory(d, n_keys=16, topk=4, d_value=None)`

Product-key memory (Lample et al., 2019): n_keys**2 memory slots are addressed with
two sets of n_keys sub-keys, so a query is matched in O(n_keys) instead of O(n_keys**2).

### `ProductKeyMemoryNet(width=32, n_keys=16, topk=4, **kw)`

MLP with a large sparse product-key memory layer between input and head.

### `ProgramGraphNetwork(n_layers=1, steps=4, **kw)`

Neural program-graph network: a gated GNN with a separate message matrix per edge type
(syntax child, next-token, data flow, control flow, ... and their reverses) for graphs
built from source code. Give node types as features and typed edges via Graph.rel_adj.

### `PropertyResult(ok: 'bool', tests_run: 'int', counterexample: 'Optional[tuple]' = None, shrunk: 'Optional[tuple]' = None) -> None`

PropertyResult(ok: 'bool', tests_run: 'int', counterexample: 'Optional[tuple]' = None, shrunk: 'Optional[tuple]' = None)

### `PrototypicalNetwork(latent_dim=16, hidden=(64,), activation='relu', n_way=None, k_shot=5, n_query=5, episodes_per_epoch=20, support_per_class=20, **kw)`

Classify by distance to class prototypes (mean embeddings); few-shot and one-shot
(k_shot=1) learning of new classes via predict(X, support=...).

### `PythonSandbox(timeout=3.0, cpu_seconds=3, memory_mb=512, strict=False)`

Run Python source in a fresh interpreter (isolated mode, minimal environment, temporary directory)
with CPU, memory, output-size and wall-clock limits; the whole process tree is killed on timeout.

The CPU, memory and file-size limits are applied with the POSIX `resource` module. Where it does not exist (Windows)
only the wall-clock timeout is enforced: a RuntimeWarning says so when the sandbox is created, `limits_enforced`
reports which limits are active, and `strict=True` raises instead of running with fewer limits.

### `QLearning(alpha=0.1, gamma=0.99, epsilon=0.3, epsilon_decay=0.995, epsilon_min=0.02, seed=None)`

Tabular Q-learning (off-policy temporal-difference control).

### `RBF(n_centers=128, **kw)`

Radial basis function network (centers/widths initialised from data, then trained).

### `REINFORCE(lr=0.003, **kw)`

Monte Carlo policy gradient with a mean-return baseline (discrete or continuous actions).

### `RTRLRNN(hidden=8, **kw)`

Simple RNN trained with exact RTRL (no backward pass through time). Cost grows as
hidden**4, so keep `hidden` small (<= 32).

### `RandomArchitectureGenerator(kinds=None, connectivity='erdos_renyi', p=0.4, min_modules=3, max_modules=6, budget=10, input_type='vector', rewire=0.2)`

Randomly assembles module graphs. connectivity: 'erdos_renyi' (each valid forward edge with
probability p), 'small_world' (ring-like local edges with random rewiring) or 'sparse' (few edges).
The same seed always gives the same architecture (and hash).

### `RandomForest(n_trees=50, max_depth=10, min_samples_leaf=1, max_features=None, task='auto', seed=None)`

Bagged decision trees with random feature subsets (sqrt(d) for classification, d/3 for regression).

### `RandomNeuralNetwork(hidden=(64, 64), **kw)`

Gelenbe random neural network (spiking-queue neurons, positive weights)
with a linear readout on the firing probabilities.

### `RandomSearch(sampler, evaluate, n_trials=27, budget=1, seed=None)`

Baseline: n_trials random configurations, each evaluated at the full budget.

### `RecurrentAttention(n_glimpses=4, **kw)`

Recurrent attention: a GRU controller repeatedly queries the whole input (`n_glimpses`).

### `RecurrentGraphNetwork(n_layers=1, **kw)`

Graph network with global state and recurrent (weight-shared) updates.

### `RelationNetwork(latent_dim=16, hidden=(64,), activation='relu', n_way=None, k_shot=5, n_query=5, episodes_per_epoch=20, support_per_class=20, **kw)`

A learned relation module scores each (query, prototype) pair.

### `RelationalGCN(hidden=32, n_layers=2, pool='sum', heads=2, steps=3, **kw)`

Relational GCN: separate weights per edge type (Graph.rel_adj).

### `Replay(capacity=500, replay_size=None, prioritized=False, alpha=0.6)`

Experience replay: stored samples from earlier tasks are mixed into every batch.
prioritized=True samples in proportion to (per-sample loss at storage time)**alpha
(a simplified, task-level version of prioritized replay).

### `ReplayBuffer(capacity, obs_dim, act_dim=None, prioritized=False, alpha=0.6)`

Ring buffer; prioritized=True samples proportionally to |TD error|^alpha with
importance-sampling weights.

### `Report(header, columns, warnings_, footer='')`

What was detected and what will be done. print(report) shows it; .columns / .warnings are data.

### `Reptile(model, inner_lr=0.02, inner_steps=5, meta_lr=0.1)`

Reptile (Nichol et al., 2018): run SGD on a task, then move the initial weights a
fraction of the way toward the adapted weights.

### `ResNet(width=128, depth=4, activation='relu', dropout=0.0, **kw)`

Residual MLP with pre-norm blocks.

### `RetrievalAugmented(knowledge, hidden=32, k=3, n_heads=4, trainable_keys=False, trainable_values=False, soft_topk=False, temperature=1.0, **kw)`

Retrieval-augmented model. `knowledge=(keys, values)`: keys (M, d_in) live in the same
space as the (unnormalised) input features, values (M, d_v) are what the model may read.
soft_topk=True replaces the hard top-k with softmax weights over all entries and
trainable_keys / trainable_values let training move the knowledge base itself.

### `RevisionLoop(propose: 'Callable', verify: 'Callable', max_rounds=5)`

Predict -> act -> observe -> revise. propose(task, attempts) returns a candidate given the earlier
attempts and their feedback (so it can re-plan instead of repeating itself); verify(candidate) returns
(ok, feedback). Stops at the first verified candidate or after max_rounds.

### `S4(hidden=32, n_layers=2, state_dim=16, **kw)`

Structured state-space sequence model (diagonal S4D variant, FFT convolution).

### `SAC(tau=0.01, batch_size=64, buffer_size=20000, learning_starts=300, lr=0.003, **kw)`

Soft Actor-Critic for continuous actions: squashed-Gaussian policy, twin critics,
target networks and an automatically tuned entropy temperature.

### `SARSA(alpha=0.1, gamma=0.99, epsilon=0.3, epsilon_decay=0.995, epsilon_min=0.02, seed=None)`

Tabular SARSA (on-policy temporal-difference control).

### `SARSALambda(lam=0.8, **kw)`

SARSA(lambda) with accumulating eligibility traces.

### `SM2Scheduler()`

SuperMemo-2 spaced repetition. review(item, quality 0-5, day) schedules the next review;
quality < 3 resets the item. due(day) lists items to practise.

### `SSMAttentionHybrid(hidden=32, n_layers=2, n_heads=4, causal=False, **kw)`

Hybrid of Mamba-style state-space blocks and attention layers.

### `SeedEnsemble(model='mlp', *, n=5, seed=0, average='proba', **model_kwargs)`

Trains ``n`` copies of a model that differ only in their random seed and averages their predictions.

model         registry name or class; model_kwargs go to its constructor. The members' seeds come from the
              ensemble's own ``seed``, so do not pass one to the model.
n             number of members. seed: the ensemble's base seed; member seeds are derived from it with numpy's
              SeedSequence, so they are independent and the whole ensemble is reproducible.
average       "proba" (default): arithmetic mean of the members' probabilities. "geometric": normalised mean of
              log-probabilities, which rewards agreement. Regression always averages the predictions.
fit(X, y, val_data=...) passes val_data (and epochs) on to members whose fit() accepts them, so patience and
early stopping work per member. After fit: ``members_`` and ``member_seeds_``.

### `SelfOrganizingMap(grid=(8, 8), sigma=None, sigma_end=0.5, lr_end=0.02, **kw)`

Self-Organizing Map (Kohonen): a grid of units whose weight vectors move toward the data so that
nearby units respond to similar inputs, giving a topology-preserving 2-D map without labels.

    som = SelfOrganizingMap(grid=(10, 10)).fit(X)
    som.transform(X)               # (row, col) of each sample's best-matching unit
    som.u_matrix()                 # distances between neighbouring units (cluster borders are ridges)
    som.label_units(X, y); som.classify(X_new)

The neighbourhood radius shrinks from `sigma` to `sigma_end` and the learning rate from `lr` to
`lr_end` over the course of fit().

### `Siamese(margin=1.0, **kw)`

Siamese network (shared encoder) trained with the contrastive loss on pairs.
X: (n, 2, d); y: 1 = similar, 0 = dissimilar.

### `SimpleRNN(hidden=32, layers=1, **kw)`

Vanilla recurrent network.

### `SimulatedAnnealing(energy, neighbor, initial, t0=1.0, cooling=0.995, steps=5000, seed=None)`

Simulated annealing (minimises energy). neighbor(state, rng) -> new state.

### `SineTasks(seed=None)`

Regression tasks y = A sin(x + phase) with random amplitude and phase.

### `SparseAttentionTransformer(window=2, stride=4, **kw)`

Transformer with sparse attention: a local window plus every `stride`-th position.

### `SpikingNetwork(hidden=(64,), n_steps=16, beta=0.9, threshold=1.0, slope=10.0, encoding='direct', **kw)`

Spiking neural network of leaky integrate-and-fire neurons, trained end to end with surrogate
gradients. Each input is presented for `n_steps` time steps; the prediction is read from the
time-averaged membrane potential of a non-spiking output layer.

encoding='direct' injects the (standardised) input as a constant current; 'rate' turns it into random
spike trains. firing_rates(X) reports the mean spike rate of every hidden layer.

### `SqueezeExcitation(width=128, depth=4, reduction=4, activation='relu', dropout=0.0, **kw)`

Residual MLP whose blocks re-weight features with a squeeze-and-excitation gate.

### `StackCore(blocks, adapters, out_dim)`

Runs the blocks one after another; a Linear adapter follows a block whose width differs from `hidden`.

### `StepLimitExceeded`

A program ran longer than its step budget.

### `SuccessiveHalving(sampler, evaluate, n_configs=27, min_budget=1, eta=3, seed=None)`

Successive halving: evaluate many configurations cheaply, keep the best 1/eta, give the
survivors eta times more budget, repeat. sampler(rng) -> config; evaluate(config, budget) -> score
(higher is better), where budget could be epochs, data size, or search depth.

### `SyntheticGradients(hidden=(64, 32), activation='relu', **kw)`

Decoupled training (Jaderberg et al., 2017): each layer is updated immediately using a
gradient *predicted* from its activations; predictors learn from the true gradients
that arrive from the layer above.

### `TCN(hidden=32, n_layers=4, kernel_size=3, dropout=0.0, readout='last', **kw)`

Temporal convolutional network (Bai et al., 2018): n_layers residual blocks of two dilated causal convolutions,
dilation 1, 2, 4, ... so the receptive field grows exponentially. Causal: step t never sees later steps, so it also
works for next-token prediction. Default readout 'last'; 'max' and 'mean' pool over the window.

### `TRPO(n_steps=512, max_kl=0.02, damping=0.1, cg_iters=10, lam=0.95, lr=0.003, vf_epochs=10, **kw)`

Trust Region Policy Optimization: natural-gradient step (conjugate gradient with
Fisher-vector products) sized to a KL limit, followed by a backtracking line search.

### `TabularPreprocessor(scale='standard', impute='median', missing_indicators='auto', max_categories=20, clip_outliers=None)`

Fitted cleaning / encoding / scaling for the feature columns. fit() learns every statistic (medians,
categories, scales) from the rows it is given; transform() applies exactly the same steps to any new
raw data. Saved to and loaded from JSON.

### `Task(support_x: 'np.ndarray', support_y: 'np.ndarray', query_x: 'np.ndarray', query_y: 'np.ndarray') -> None`

Task(support_x: 'np.ndarray', support_y: 'np.ndarray', query_x: 'np.ndarray', query_y: 'np.ndarray')

### `TemperatureScaler(bounds=(0.05, 20.0))`

Temperature scaling (Guo et al. 2017) applied to probabilities: p' is the softmax of log(p) / T. T > 1 softens
over-confident probabilities, T < 1 sharpens under-confident ones; the predicted class never changes. T is fitted
by minimising log loss on rows the model was not trained on (a 1-D convex problem, solved by golden-section
search).

### `TemplateFiller(template)`

Slot-based code construction: a template with {{slots}} is completed from candidate fragments.
Every filled program is parsed, so structurally invalid fragments are rejected.

### `TemporalContrastive(horizon=4, temperature=0.2, **kw)`

Temporal contrastive / predictive representation learning on sequences (n, T, d).

### `TestReport(passed: 'int', total: 'int', failures: 'List[tuple]' = <factory>, compile_ok: 'bool' = True, message: 'str' = '') -> None`

TestReport(passed: 'int', total: 'int', failures: 'List[tuple]' = <factory>, compile_ok: 'bool' = True, message: 'str' = '')

### `TextModel(model='mlp', *, vectorizer=None, mode='auto', **model_kwargs)`

Any registry model (or class) behind raw-text fit / predict / evaluate.

model         registry name such as "mlp", "naive_bayes", "lstm", "transformer_encoder", or a model class.
mode          "auto" (default): sequence / attention models get token ids, everything else TF-IDF features;
              or force "tfidf" / "tokens".
vectorizer    an unfitted TextVectorizer / TokenEncoder to control max_features, svd, max_len, ...
model_kwargs  passed to the model's constructor (seed=, hidden=, epochs=, ...). For token mode,
              vocab_size= is filled in from the fitted vocabulary.

The encoder is fitted on the documents given to fit() only. ``.model`` is the underlying model (its
``.module`` is the raw PyTorch module for neural models) and ``.vectorizer`` the fitted encoder.

### `TextVectorizer(max_features=5000, min_df=2, ngram_range=(1, 1), lowercase=True, sublinear_tf=True, svd=None, seed=0)`

TF-IDF features, optionally reduced to ``svd`` dimensions. Fitted on the documents you pass to fit().

max_features   keep the most frequent terms (by document frequency); min_df drops terms in fewer documents.
ngram_range    e.g. (1, 2) adds word pairs. sublinear_tf uses 1 + log(tf). Rows are L2-normalised.
svd            None, or the number of components of a truncated SVD (latent-semantic features).

### `ThompsonBandit(n_arms, seed=None)`

Beta-Bernoulli Thompson sampling (rewards in [0, 1]).

### `TokenEncoder(vocab_size=5000, max_len=128, min_count=2, lowercase=True)`

Words -> integer ids of shape (n, max_len): 0 = padding, 1 = unknown word, 2.. = vocabulary.

Documents longer than max_len keep their first max_len tokens. After fit(), ``vocab_size_`` is the value
to give a sequence model as ``vocab_size=`` (TextModel does that for you).

### `TrainingDivergedError`

Raised when the training loss becomes NaN or infinite. `model.training_report()` still describes the run up to that point.

### `TrainingReport(data)`

What was recorded while a model trained: losses, gradient norms, clipping, and whether it diverged.
Print it, or use `.to_dict()`. The observations are descriptions with stated thresholds, not verdicts about the cause.

### `TransformerDecoder(hidden=32, n_layers=2, n_heads=4, n_kv_heads=None, window=None, stride=None, causal=None, dropout=0.0, pos='sinusoid', norm='layernorm', ff='gelu', flex=False, **kw)`

Causal Transformer; use fit(tokens) with vocab_size for language modelling.

### `TransformerEncoder(hidden=32, n_layers=2, n_heads=4, n_kv_heads=None, window=None, stride=None, causal=None, dropout=0.0, pos='sinusoid', norm='layernorm', ff='gelu', flex=False, **kw)`

Transformer encoder: bidirectional self-attention with a mean-pooled readout over the sequence.

### `TransformerLayer(d, n_heads=4, n_kv_heads=None, ff_mult=2, attention='full', window=None, stride=None, causal=False, cross=False, dropout=0.0, pos='sinusoid', norm='layernorm', ff='gelu', flex=False)`

Pre-norm layer: self-attention (full / local / sparse / linear), optional
cross-attention to `context`, feed-forward. pos says how positions are encoded: 'sinusoid' (added by the core),
'rope' or 'alibi' (applied here), or 'none'. norm is 'layernorm' or 'rmsnorm'; ff is 'gelu' or 'swiglu'.

### `Tree(x: 'np.ndarray', children: 'List[List[int]]' = <factory>, root: 'int' = 0) -> None`

Tree(x: 'np.ndarray', children: 'List[List[int]]' = <factory>, root: 'int' = 0)

### `TreeLSTM(hidden=32, **kw)`

Tree-LSTM over tree-structured inputs.

### `TreeStructuredNetwork(hidden=32, **kw)`

Recursive (tree-structured) neural network.

### `TripletNetwork(margin=1.0, **kw)`

Triplet network: X is (n, 3, d) = (anchor, positive, negative).

### `TwinTower(temperature=0.2, **kw)`

Two separate encoders (e.g. query and item) trained so that matching pairs score
highest among the batch (in-batch softmax). X: (n, 2, d) of matching pairs; both
towers read the same feature width.

### `UCB1(n_arms, c=2.0, seed=None)`

UCB1 multi-armed bandit (upper-confidence-bound exploration).

### `UnitTests(function, cases, backend='python', sandbox=None)`

Unit tests for one function. cases: [(args_tuple, expected)]. Backends: 'python' (default) restricted
in-process evaluator for small generated functions; 'python-subprocess' runs the source in a
resource-limited child process (any Python is allowed there).

### `UniversalTransformer(n_steps=4, **kw)`

Universal Transformer: one shared layer applied repeatedly (`n_steps`).

### `VAE(beta=1.0, **kw)`

Variational autoencoder with a `beta`-weighted KL term; `sample()` draws new points.

### `VectorStore(dim, lsh_bits=0, n_tables=6, seed=0)`

Cosine-similarity k-NN store. With lsh_bits > 0 it also keeps random-hyperplane LSH tables for
approximate search (search(..., exact=False)); exact search is always available.

## Functions

### `ablate_edge(spec, edge)`

Remove one connection (the destination must keep another input).

### `ablate_module(spec, module_id, kinds={'mlp': ('vector', 'vector', 1), 'resnet': ('vector', 'vector', 2), 'hopfield': ('vector', 'vector', 1), 'case_memory': ('vector', 'vector', 1), 'lstm': ('sequence', 'vector', 2), 'transformer': ('sequence', 'sequence', 3), 'retriever': ('vector', 'sequence', 2), 'gnn': ('graph', 'vector', 2)})`

Remove a module, reconnecting its predecessors to its successors where types allow.

### `auto_model(source, target=None, model='mlp', *, task='auto', prepare=None, fit=None, seed=0, window=None, image_shape=None, **model_kwargs)`

Load, clean, split, train and evaluate in one call.

    result = sc.auto_model("data.csv", target="Purchased", model="mlp", hidden=(64, 32))
    result.metrics            # {'test': {'accuracy': ...}}
    result.predict(new_rows)  # original labels

The model's family decides the preparation: vector / classical models get a tabular table; sequence models
need window=...; the CNN needs flat pixel columns (image_shape=(C, H, W) if not square). `prepare` and `fit`
are dicts of options for Dataset.prepare and model.fit; everything else goes to the model constructor.

### `available(family=None, include_hidden=False, tier=None)`

Names of registered entries, optionally filtered by family or support tier (see tier_of). Hidden
helpers (for example the `unit_tests` runner, which is not a model) are left out unless include_hidden=True.

### `available_blocks()`

Names that can be used as blocks: the sequence and attention models built on the shared core interface (RNNs,
state-space models, convolutions, transformers, ...) and any block added with register_block.

### `benchmark(models, X, y=None, groups=None, seeds=5, baselines=True, *, task='auto', metric=None, test_size=None, val_size=None, epochs=None, scale_target=True, show=True, split='auto', n_folds=5, purge=0, embargo=0, window=None, time=None, keep_predictions=True, lm_kwargs=None)`

Compare models fairly and print a table.

models     registry names ("mlp"), (name, kwargs) tuples, model classes, functions seed -> fresh model, or a
           dict {label: any of those}. A fresh model is built for every run and receives seed=<seed>.
X, y       numeric features (n, ...) and a 1-D target. Integer / bool / string y is classification,
           float y is regression (override with task=). With task="lm", X is an integer token array
           (rows, length >= 2) - for example from sc.pack_tokens - and y is omitted: each model is trained
           with fit_lm on the training rows and scored by next-token loss (and perplexity) on the test rows,
           against a unigram and a bigram prior baseline. lm_kwargs goes to fit_lm (max_steps, batch_size, ...).
groups     one group id per row. Whole groups go to train, validation or test, so rows from the same source
           never straddle the split. None means random rows, which the table flags as possibly leaky.
seeds      an int (seeds 0..n-1) or a list of ints. Each seed changes the model init (and, for random and grouped
           splits, the split).
baselines  adds a class-prior (classification: predicts the most frequent class and gives the training class
           frequencies as probabilities) or train-mean (regression) baseline and a standardised scikit-learn
           linear model (logistic / ridge). scikit-learn is optional: if it is missing the second baseline is
           skipped and the table says so (pip install saturncube[bench]).
metric     ranking metric. Classification: accuracy, balanced_accuracy, macro_f1, or the probability metrics
           log_loss, brier, ece (lower is better; models without predict_proba score n/a). Regression: r2,
           rmse, mae.
split      "auto" (grouped if groups is given, else random), "random", "grouped", or "walk_forward" for time
           series: n_folds forward-chaining folds over the rows in order (or ordered by time=), each trained on
           the past only. purge drops that many rows before the validation and test blocks (use at least
           window + horizon - 1 for windowed features and forward labels); embargo drops rows after earlier test
           blocks from later training sets; window=None grows the training set, window=k keeps the last k rows.
           The table's std is then over folds, and result.fold_table() lists every fold.
test_size, val_size   row fractions per split (defaults 0.25 / 0.15; walk-forward: per fold, 0.1 / 0.1). Groups
           are added until the fraction is reached, so actual sizes vary. The validation part is passed as
           val_data to models whose fit() accepts it; every model and baseline trains on the same training rows.
epochs     overrides fit(epochs=...) for models that accept it.
scale_target   regression only: models train on a standardised target and are scored on the original scale.
keep_predictions   keep each classifier's test probabilities in result.predictions (used by result.reliability()).
show       print the table (the result is returned either way).

Returns a BenchmarkResult. A model that fails on a run is recorded, not fatal; a misspelled model name or
invalid data raises immediately.

### `bootstrap_ci(values, stat=<function mean>, n_boot=2000, alpha=0.05, seed=None)`

(no docstring)

### `brier_score(y, proba, classes=None)`

Mean over rows of the squared distance between the probability vector and the one-hot label (0 = perfect,
2 = worst). Lower is better.

### `check_arrays(X, y=None, expect='tabular')`

Validate model input and raise an error that explains what to fix. Returns the arrays as float32 / ndarray.

### `check_property(prop, gens, n=200, seed=0, max_shrinks=2000)`

Run prop(*args) on n random inputs. On failure, shrink the counterexample to a minimal one.

### `check_python(source)`

Parse Python source and reject anything outside a small, side-effect-free subset (no imports,
attributes, comprehensions, classes, lambdas, exponentiation, dunder names ...). Returns the AST.

### `create(name, *args, **kwargs)`

Build a model by registry name: create("kan", hidden=(16,)).

### `describe_block(name, show=True)`

Describe a block: what it is, the options it accepts with their defaults, and what is set on Architecture instead.
Returns the text (and prints it unless show=False).

### `differential_test(candidate, reference, gens, n=300, seed=0)`

Property: the candidate agrees with a trusted reference on random inputs.

### `distill(teacher, student, X, y=None, T=2.0, alpha=1.0, epochs=None)`

Train `student` to imitate `teacher` on X (labels default to the teacher's predictions).

### `evaluate_lm(model, tokens, batch_size=None)`

Mean next-token cross-entropy (natural log) of `tokens` (rows, length) under a fitted language model.
Perplexity is exp() of it. Used by fit_lm's validation and by sc.benchmark(task='lm').

### `execute(spec, runners, x)`

Run an architecture. runners[kind](inputs, params) -> output; sources receive x, other modules
receive the output of their single predecessor or a list of outputs. Returns {sink_id: output}.

### `expected_calibration_error(y, proba, bins=10, classes=None)`

Weighted average over confidence bins of |accuracy - confidence| (top-label, equal-width bins).
With few rows the estimate is biased upwards; compare models on the same number of rows.

### `fit_curriculum(model, X, y, difficulty=None, stages=4, epochs_per_stage=None)`

Train on progressively larger, easiest-first subsets. `difficulty` is an array or a
callable (X, y) -> array; the default scores samples by the loss of a briefly trained
pilot copy of the model.

### `fit_self_paced(model, X, y, rounds=6, growth=1.5, warmup_epochs=5, epochs_per_round=10, start_quantile=0.5)`

Self-paced learning (Kumar et al., 2010): each round trains only on samples whose
current loss is below a threshold lambda, which grows so harder samples join later.

### `format_reliability(table)`

The reliability table as aligned text.

### `full_factorial(factors)`

Every combination of factor levels: {name: [levels]} -> list of {name: level}.

### `holm_correction(pvalues, alpha=0.05)`

Holm-Bonferroni: which hypotheses can be rejected while controlling the family-wise error rate.

### `ints(lo=-100, hi=100)`

(no docstring)

### `latin_hypercube(n, ranges, seed=None)`

n samples in len(ranges) dimensions; every dimension has exactly one sample in each of n equal strata.

### `lists(elem, max_len=8)`

(no docstring)

### `load_dataset(source, target=None, *, header=True, delimiter=None, names=None)`

Load a CSV/TSV path, pandas DataFrame, dict of columns, list of dicts or 2-D array as a Dataset.

### `load_pipeline(path)`

Load a saved Pipeline (from Prepared.save) to prepare new data for inference.

### `log_loss(y, proba, classes=None, eps=1e-15)`

Mean negative log probability given to the true class (natural log). Lower is better; a model that knows
nothing about the rows but the class frequencies scores the entropy of those frequencies.

### `make_mask(T, causal=False, window=None, stride=None, device=None)`

Boolean (T, T) attention mask. **True means the query row may attend to the key column**
(the convention of torch.nn.functional.scaled_dot_product_attention's boolean `attn_mask`).
window -> a local band of +-window positions; stride -> every stride-th position as well (sparse, Child et al.);
causal -> only positions at or before the query. The result is cached and shared: do not modify it in place.

### `make_optimizer(name, params, lr=None, weight_decay=0.0, module=None, **kw)`

(no docstring)

### `pack_tokens(sequences, block_size, eos_id=None, drop_remainder=True, pad_id=None)`

Concatenate token sequences into one stream (with eos_id after each, if given) and cut it into rows of block_size.
Returns an int64 array (rows, block_size) ready for fit_lm. The last partial row is dropped, or padded with pad_id when
drop_remainder=False (pad_id is then required).

### `permutation_test(a, b, n_perm=5000, seed=None)`

Two-sided permutation test for a difference in means; returns the p-value.

### `python_facts(source)`

Datalog facts from Python source: func(f), param(f, x), call(f, g), assigns(f, x), reads(f, x).

### `query(model, X_pool, n=10, strategy='entropy', seed=None)`

Active learning: indices of the n pool samples to label next.

### `register(name, family='vector', hidden=False)`

Register a class under `name`. hidden=True keeps it creatable by name but out of available().

### `register_block(name, factory=None, replace=False)`

Register a custom block under a name, so that `Architecture(blocks=[name])` can use it and a saved model can be
loaded again by name (the module that calls this must be imported before loading). The factory takes the hidden size
and the block's options and returns an nn.Module mapping (batch, steps, hidden) to (batch, steps, width).
Usable as a decorator: ``@sc.register_block("my_block")``.

### `reliability_table(y, proba, bins=10, classes=None)`

Top-label reliability: rows are equal-width confidence bins; each says how many predictions fell in it,
their mean confidence, and how often the predicted class was right. A calibrated model has accuracy close to
confidence in every bin. Returns a list of dicts (empty bins are omitted).

### `run_bandit(bandit, env, steps=1000)`

Play a Bernoulli bandit; returns the reward at each step.

### `run_py(source, function, *args, max_steps=200000)`

Run `function(*args)` from `source` in the restricted evaluator with a step budget.

### `split_indices(n, test_size=0.2, val_size=0.0, seed=0, y=None, stratify=True, chronological=False)`

Row indices for (train, val, test). Stratified by class when y is given; chronological keeps order.

### `tier_of(model)`

The support tier of a registry name or class: 'core' (documented, tested, supported), 'research'
(experimental models and learning methods whose results need tuning) or 'extensions' (standalone tools).

### `to_python(node)`

Print an expression AST as a Python expression.

### `tokenize_text(text)`

Lower-cased words; camelCase and snake_case identifiers are split into their parts.

### `transfer(source, target, input_dim=None, output_dim=None, task=None, classes=None, freeze=True)`

Initialise `target` from a fitted `source` model: every parameter with the same name
and shape is copied (typically everything except a new output head) and, if freeze=True,
frozen. Then call target.fit(X, y) on the small new dataset.

### `tree_size(node)`

(no docstring)

### `validate(spec, budget=None, kinds={'mlp': ('vector', 'vector', 1), 'resnet': ('vector', 'vector', 2), 'hopfield': ('vector', 'vector', 1), 'case_memory': ('vector', 'vector', 1), 'lstm': ('sequence', 'vector', 2), 'transformer': ('sequence', 'sequence', 3), 'retriever': ('vector', 'sequence', 2), 'gnn': ('graph', 'vector', 2)}, input_type=None)`

Raise ValueError unless the spec is acyclic, type-compatible, connected and within budget.

### `walk(node)`

Depth-first traversal yielding every AST node.

### `walk_forward_splits(n, n_folds=5, test_size=0.1, val_size=0.1, purge=0, embargo=0, window=None, min_train=10)`

Walk-forward (forward-chaining) folds over n time-ordered rows: a list of dicts with row positions
``train``, ``val`` and ``test``. The test blocks are consecutive and cover the last ``n_folds * test_size`` of
the series; each fold trains on the past only:

    |<- train ->| purge |<- val ->| purge |<- test ->|   (then the next fold's blocks slide forward)

test_size, val_size  a fraction of n, or a number of rows (val_size 0 gives no validation block).
purge     rows dropped before the validation block and before the test block. If a row's features look back
          ``window`` rows and its label looks ahead ``horizon`` rows, use purge >= window + horizon - 1, otherwise
          the last training rows share bars with the first validation or test rows.
embargo   rows dropped from every later fold's train and validation sets, directly after each earlier test block
          (a conservative extra on top of purge; 0 disables it).
window    None: expanding training window. An int: only the last ``window`` rows before the purge gap (rolling).

### `warmup()`

Pay PyTorch's one-time start-up cost now. Returns the seconds spent (0.0 if already warm).

The first torch.optim optimizer built in a process makes PyTorch import ~900 modules lazily: about a second on
a warm machine and 10-20 s on a cold disk (Colab, first run after install). It is PyTorch's cost, not a
property of any model, but it lands on whichever model is fitted first, so call this before timing anything.

## Other

### `MODULE_KINDS`

dict() -> new empty dictionary
dict(mapping) -> new dictionary initialized from a mapping object's
    (key, value) pairs
dict(iterable) -> new dictionary initialized as if via:
    d = {}
    for k, v in iterable:
        d[k] = v
dict(**kwargs) -> new dictionary initialized with the name=value pairs
    in the keyword argument list.  For example:  dict(one=1, two=2)

### `OPTIMIZERS`

Built-in mutable sequence.

If no argument is given, the constructor creates a new empty list.
The argument must be an iterable if specified.

### `PY_GRAMMAR`

dict() -> new empty dictionary
dict(mapping) -> new dictionary initialized from a mapping object's
    (key, value) pairs
dict(iterable) -> new dictionary initialized as if via:
    d = {}
    for k, v in iterable:
        d[k] = v
dict(**kwargs) -> new dictionary initialized with the name=value pairs
    in the keyword argument list.  For example:  dict(one=1, two=2)

### `REACHABILITY_RULES`

Built-in mutable sequence.

If no argument is given, the constructor creates a new empty list.
The argument must be an iterable if specified.

### `REGISTRY`

dict() -> new empty dictionary
dict(mapping) -> new dictionary initialized from a mapping object's
    (key, value) pairs
dict(iterable) -> new dictionary initialized as if via:
    d = {}
    for k, v in iterable:
        d[k] = v
dict(**kwargs) -> new dictionary initialized with the name=value pairs
    in the keyword argument list.  For example:  dict(one=1, two=2)

### `TEMPLATES`

dict() -> new empty dictionary
dict(mapping) -> new dictionary initialized from a mapping object's
    (key, value) pairs
dict(iterable) -> new dictionary initialized as if via:
    d = {}
    for k, v in iterable:
        d[k] = v
dict(**kwargs) -> new dictionary initialized with the name=value pairs
    in the keyword argument list.  For example:  dict(one=1, two=2)

### `TIERS`

Built-in immutable sequence.

If no argument is given, the constructor returns an empty tuple.
If iterable is specified the tuple is initialized from iterable's items.

If the argument is a tuple, the return value is the same object.

### `architecture`

Architecture builder: stack existing sequence blocks into one model, with checks that run before any training.

``Architecture(blocks=[...])`` is an ordinary SaturnCube model (``fit / predict / evaluate / save / load``, usable in
``sc.benchmark``). Each block is a registered sequence model used as a building block: its core is taken from the
model's ``make_core()``, so every sequence and attention model that is built on the shared ``Core`` interface can be
stacked. All blocks work on the same ``(batch, steps, hidden)`` tensor.

The checks are measured, not declared: at construction the stack is run once on small random input to record each
block's output shape and parameter count, and causality is probed by perturbing the later steps and seeing whether
earlier outputs change.

### `attention`

Attention and Transformer family (A3).

### `base`

Shared base class, trainer and registry for saturncube models.

### `calibration`

Probability quality: metrics, reliability table, prior-shift correction, temperature scaling.

    sc.log_loss(y, proba); sc.brier_score(y, proba); sc.expected_calibration_error(y, proba)
    print(sc.format_reliability(sc.reliability_table(y, proba)))

    cal = sc.Calibrated("mlp", epochs=40).fit(X_train, y_train, val_data=(X_val, y_val))
    cal.predict_proba(X_test)        # prior-shift corrected and temperature scaled, both fitted on the validation rows

``proba`` has one column per class in the order of ``model.classes_`` (sorted labels). ``y`` holds labels; pass
``classes=`` when they are not already the integers 0..k-1.

### `classical`

Classical machine learning with the same fit / predict / evaluate interface:
decision tree + random forest, k-means and Gaussian naive Bayes (pure NumPy).

### `codegen`

Code representation and generation. Grammar-based generation (random or guided),
template / sketch filling, and a byte-level BPE tokenizer for token-level models.

### `cognition`

Problem-solving strategies inspired by human learning. Spaced repetition (SM-2),
interleaved practice, and a predict-act-observe-revise loop with confidence monitoring.

### `data`

Automatic preparation of messy datasets for SaturnCube models.

    data = sc.load_dataset("data.csv", target="Purchased")      # CSV path, DataFrame, dict, array, list of dicts
    print(data.report())                                        # what was detected and what will be done
    prepared = data.prepare(test_size=0.2, seed=0)              # clean, encode, split, scale (fit on train only)
    model = sc.MLP().fit(prepared.X_train, prepared.y_train)
    prepared.decode_target(model.predict(prepared.X_test))      # back to the original labels

Other model types: data.prepare_sequences(...) (windows for sequence models) and data.prepare_images(...)
(flat pixel columns -> images for the CNN). sc.auto_model(...) does the whole pipeline in one call.

Only NumPy and the standard library are needed; pandas DataFrames are accepted when pandas is installed.
Nothing is transformed silently: report() lists every decision and each one can be overridden.

### `deeprl`

Deep reinforcement learning (B5): value-based, policy-gradient, actor-critic, trust-region,
maximum-entropy, model-based and preference-based methods.

Environment protocol: reset() -> obs (float vector); step(a) -> (obs, reward, done).
Discrete envs expose n_actions and obs_dim; continuous envs expose action_dim, action_high and
obs_dim. Wrap integer-state envs with saturncube.OneHotObs.

### `ensemble`

Seed ensembles: n copies of one model that differ only in their random seed, averaged.

    ens = sc.SeedEnsemble("mlp", n=5, seed=0, epochs=40).fit(X_train, y_train, val_data=(X_val, y_val))
    ens.predict_proba(X_test)        # mean of the five members' probabilities
    ens.disagreement(X_test)         # per row: how much the members disagree (a cheap uncertainty signal)

A single run of a small network is a noisy draw: different seeds give different test scores and often different
predictions. Averaging probabilities removes much of that noise. For classifiers the log loss of the averaged
probabilities can never be worse than the average of the members' log losses (Jensen's inequality).

### `evaluation`

Fair model comparison: group-disjoint splits, several seeds, automatic baselines, a printed table.

    result = sc.benchmark(["mlp", "random_forest", "kan"], X, y, groups=source_ids, seeds=5)

Every model sees exactly the same train / validation / test rows for a given seed. Test rows are never
passed to fit(). When ``groups`` is given, whole groups (images, patients, theorem families, ...) go to
one side of the split, so rows that share a source cannot leak between train and test.

### `experiment`

Randomization and experimental design. Seed-reproducible random architecture graphs with
type constraints and a cost budget (plus ablation), Latin hypercube / factorial designs, and the
statistics needed to compare results (bootstrap CI, permutation test, Holm correction).

### `graph`

Graph, tree and pointer networks (A5).

Node-level tasks: fit(Graph, y, train_mask=...). Graph-level tasks: fit([Graph, ...], y).
Graphs use dense adjacency (A[i, j] = 1 means an edge j -> i, i.e. j sends to i), which suits
graphs up to a few thousand nodes in total.

### `layers`

Plain torch.nn modules used by the vector-family models.

### `lm`

Language-model training: a causal-LM trainer with gradient accumulation, a learning-rate schedule, mixed precision,
evaluation and exact checkpoint resume, and a helper that packs token streams into fixed-length training rows.

`model.fit_lm(tokens, ...)` is available on every sequence model built with `vocab_size` (including `sc.Architecture`).
Checkpoints are written and read as plain tensors and numbers (torch.load(weights_only=True)), so resuming one cannot run code.

### `memory`

Memory and associative networks (A2 Hopfield, A4 memory models).

### `meta`

Meta-learning, transfer, curriculum / self-paced learning and generative replay (B6).

### `metric`

Metric learning and few-shot learning (A4, B6).

Pair / triplet models take X of shape (n, 2, d) / (n, 3, d). Episodic models (prototypical,
relation, matching) train on labelled data but can classify *new* classes from a few support
examples: model.predict(X, support=(X_support, y_support)).

### `optim`

Optimizer factory: torch.optim plus Lion and LAMB.

### `pycode`

Python program tools used by synthesis and verification.

* check_python / run_py: a restricted, step-limited evaluator for small generated Python functions,
* PythonSandbox: runs arbitrary Python in a separate process with CPU / memory / time limits (the CPU, memory and
  file-size limits need the POSIX `resource` module; on Windows only the wall-clock limit is enforced, see PythonSandbox),
* python_facts: Datalog facts (calls, assignments, reads) extracted with the standard `ast` module.

SECURITY NOTE: run_py is a convenience for checking *small generated arithmetic-style functions* quickly;
it is NOT a security boundary. PythonSandbox adds process-level limits but no network or filesystem
isolation. Run untrusted code in a container or VM.

### `retrieval`

Memory and retrieval. BM25 keyword search, a cosine-similarity vector store with an
optional locality-sensitive-hashing index, and a case library (episodic memory / case-based
reasoning) with a forgetting policy and consolidation.

### `rl`

Reinforcement learning and bandits (B5, tabular and contextual-linear).

### `rules`

Learning rules that replace ordinary backpropagation (vector family).

### `search`

Search and optimization. Genetic algorithm, successive halving (with a random-search
baseline) and simulated annealing. All are gradient-free and work on any evaluable object.

### `sequence`

Sequence family: recurrent, reservoir and state-space models (A2).

Input is (n, T, d) floats, or (n, T) integer tokens when vocab_size is given. Targets:
  * y per sequence (readout='last' or 'mean')  -> sequence classification / regression
  * y per step     (readout='all')             -> tagging
  * y=None with vocab_size                     -> next-token prediction (language modelling)

### `spiking`

Spiking and biologically inspired models: a leaky integrate-and-fire spiking network trained with
surrogate gradients, and a Self-Organizing Map.

### `strategies`

Plug-in strategies for continual learning, replay, distillation and active learning (B6).

### `symbolic`

Program synthesis and symbolic reasoning: a small expression AST, enumerative synthesis of programs
from input/output examples, and a Datalog-style forward-chaining rule engine.

### `text`

Raw text in, any model out.

    clf = sc.TextModel("naive_bayes").fit(train_docs, train_labels)   # TF-IDF features
    clf = sc.TextModel("lstm", hidden=32).fit(train_docs, train_labels)  # token ids, chosen automatically
    clf.predict(new_docs); clf.evaluate(test_docs, test_labels)

Text is turned into numbers by one of two small encoders that are fitted on the training documents only
(vocabulary, document frequencies and SVD directions never see validation or test text):

* TextVectorizer  words -> TF-IDF vectors (optionally reduced with a truncated SVD): for tabular models.
* TokenEncoder    words -> padded integer ids: for sequence / attention models (they take ``vocab_size=``).

Limits: no stemming, stop-word lists or subword tokenisation; TF-IDF matrices are dense, so keep
``max_features`` modest (a guard stops matrices above ~1.6 GB). Padding id 0 is an ordinary learned token
because the sequence models do not mask padding, so choose ``max_len`` close to your typical document length.

### `unsupervised`

Unsupervised / self-supervised family (B4) and Hebbian-style learning rules (B3).

fit(X) takes no labels; transform(X) returns the learned representation.

### `vector`

Vector/tabular family: input is a (n_samples, n_features) array.

### `verify`

Verification: unit testing of generated functions (restricted in-process evaluator or a resource-limited
child process) and property-based testing with shrinking (test-case minimization).

SECURITY NOTE: the Python backends limit steps, CPU, memory and time but are NOT a security boundary (no network or
filesystem isolation). Run untrusted code in a container or VM.

### `vision`

Image models. Input is a float array of shape (n, channels, height, width) (PyTorch convention),
(n, height, width) for grayscale, or (n, height, width, channels) with channels_last=True.
