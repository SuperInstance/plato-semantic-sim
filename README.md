# plato-semantic-sim

Jaccard + cosine similarity for tiles.

## Rust

Brute-force search and k-means over vectors you supply. It computes no
embeddings and no meaning.

```rust
use plato_semantic_sim::{SemanticSim, SimConfig};

let mut sim = SemanticSim::new(SimConfig::default()); // cosine, normalised
sim.add("a", vec![1.0, 0.0], "x", Default::default())?;
sim.add("b", vec![0.0, 1.0], "y", Default::default())?;
assert_eq!(sim.find_similar(&[0.9, 0.1], 1)?[0].id, "a");
# Ok::<(), plato_semantic_sim::SimError>(())
```

Also Euclidean, Manhattan and dot product. Scores are higher-is-better, so
distances come back negated. With `normalize: true` (the default) vectors are
scaled to length 1 before any metric.

## Install

`cargo add plato-semantic-sim` (see crates.io).

The Python package in this repository (`pip install plato-semantic-sim`) scores
text and shares no code with the crate.

## Licence

MIT
