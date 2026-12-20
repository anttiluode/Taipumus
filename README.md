# Taipumus

*Finnish: a leaning, a tendency. Something you have because of how you have lived.*

**Can a system learn how readily to return to something it has done before?**

This follows [CorticalTransformer](https://github.com/anttiluode/CorticalTransformer), where a controller learned when to keep or change an
operation, and [PortablePlatonicLLMoperations](https://github.com/anttiluode/PortablePlatonicLLMoperations), where that controller chose
operations inside SmolLM2. Both lacked a third ingredient. [The layer 6b theory of attention](https://doi.org/10.1016/j.neuron.2025.11.024)
describes synapses that strengthen with use and stay strengthened after activity stops: not a memory of *what* was being done, but of
how easy it is to start again.

| Part | Question it answers |
|---|---|
| Active state | What am I doing now? |
| Evidence gains | How much should one success or failure change that? |
| **Trace** | How practised is each operation, even while it is silent? |

The trace only biases the next competition between operations. It never amplifies the operation itself, because in SmolLM2 amplifying the
shared part of an operation destroyed it.

## First result (20 December 2026)

Six operations, unsignalled switches, success feedback that is wrong 18% of the time. Seven predictions were
[committed before the first run](PREDICTIONS.md). Full numbers, including what went against expectations: [RESULTS.md](RESULTS.md).

- In a world where favourites keep returning, a trace raised right choices from **71.6% to 76.9%**.
- In a world with no favourites it did **not help** (-0.4 points). In a world where old operations go stale, controllers learned a
  **negative** trace: avoid what you have just practised.
- Two systems with **identical weights** and different lives made different choices on identical evidence. Swapping only the trace swapped them.
- The cost is real: a practised system is **slower at anything new**, and practice that never worked still formed a habit.

**This is a toy.** The operations are abstract, no language model is involved, and the trace is designed by hand; only its sign, strength
and time scale are learned. It resembles known models of habit and choice repetition in psychology, and no novelty is claimed. It is not
evidence about real layer 6b.

## Run

Python 3.10+, NumPy and PyTorch. About a minute on an RTX 3060.

```bat
python3.13 taipumus.py
python3.13 forced_practice.py runs\YOUR_RUN
```

## Next

1. Replace the abstract body with real operations in SmolLM2, which first needs more than two of them.
2. Let the system learn *when* to trust its habits, so a new situation does not cost so much.
3. Two time scales of trace, as the layer 6b paper describes, and a test that could tell them apart.
