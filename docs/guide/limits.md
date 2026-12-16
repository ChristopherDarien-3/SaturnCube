# Results, design notes and known limitations

What the example runs showed, why things are the way they are, and what does not work or is not tested.

## Example results

`examples/compare_optimizers.py` trains the same MLP with each optimizer, plus `fa` and `dfa`, on the same synthetic task. Results vary a lot with learning rate and seed, so treat it as a smoke test, not a ranking.

`examples/compare_all.py` runs every model with default settings on a synthetic 3-class nonlinear problem (1000 samples, 8 features, seed 0):

```text
model        params  accuracy
deep_ffn     335107     0.836
densenet      16899     0.916
deq            4867     0.932
elm            6147     0.640
gated_moe      6312     0.888
highway      133635     0.908
hypernet      11219     0.860
implicit       4891     0.932
kan            1584     0.908
mlp            9603     0.912
moe            3120     0.892
random_nn      9795     0.952
rbf            1412     0.832
resnet       134915     0.940
senet        168323     0.916
```

This is a single small run on toy data, meant to show the interface working, not to rank the architectures.

## Design notes

- **A common interface, not a common implementation.** Each model keeps its own requirements. ELM has no epochs, DEQ differentiates through a fixed point, and MoE adds an auxiliary loss, all behind the same `fit()`.
- **Escape hatch.** `.module` always returns the underlying `nn.Module`.
- **Registry.** Models register by name, which makes experiment loops and future model families easy to add.

## Known limitations

- Image support is a single compact CNN, and the spiking / biologically inspired family has two models (LIF network, SOM); neither is a replacement for a dedicated vision or neuromorphic library.
- Most models are tested on small synthetic problems only. There is no GPU testing, and no handling of categorical features or missing values.
- Regression targets are not standardized inside models, so very badly scaled targets may train slowly (`sc.benchmark` and `prepare(scale_target=True)` standardize them for you).
- `sc.benchmark` compares models on one numeric array (it does not take raw text yet) and its walk-forward folds are fixed across seeds; its linear baseline is deliberately simple, so beating it is a low bar. Group sizes make the actual split fractions approximate, and with few seeds the std itself is noisy.
- `cnn1d` and `tcn` are new: on small synthetic motif tasks they matched `gru` but did not beat it, their default readouts (`mean`, `last`) were clearly worse than `readout="max"` on a pattern-anywhere task, and zero padding lets `cnn1d` detect the edges of the window (details in [docs/CONV_SEQUENCE.md](https://github.com/ChristopherDarien-3/SaturnCube/blob/HEAD/docs/CONV_SEQUENCE.md)). No real-data evidence yet.
- The alternative learning rules (`forward_gradient`, `local_error`, `synthetic_gradients`, `equilibrium_propagation`, `contrastive_hebbian`, `predictive_coding`) need tuning on harder problems.
- `MoE` evaluates all experts and masks them, so it is correct but not sparse-efficient. `deep_ffn` is deliberately large for toy problems; shrink `hidden` for small datasets.
- Graph models use dense adjacency, so they suit up to a few thousand nodes in total. Deep RL is tested on tiny environments.
- `LwF` helps little in class-incremental settings, which is a known weakness of the method.
- Only a few techniques are implemented in each of the tool areas above (for example, search has three algorithms).
