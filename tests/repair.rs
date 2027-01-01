use plato_semantic_sim::*;

fn sim(metric: SimilarityMetric) -> SemanticSim {
    SemanticSim::new(SimConfig {
        metric,
        normalize: false,
        ..SimConfig::default()
    })
}

fn nearest(metric: SimilarityMetric) {
    let mut s = sim(metric);
    let _ = s.add("near", vec![1.0, 0.0], "", Default::default());
    let _ = s.add("far", vec![9.0, 9.0], "", Default::default());
    let found = format!("{:?}", s.find_similar(&[0.0, 0.0], 1));
    assert!(found.contains("near"), "{found}");
}

#[test]
fn euclidean_returns_the_nearest() {
    nearest(SimilarityMetric::Euclidean);
}

#[test]
fn manhattan_returns_the_nearest() {
    nearest(SimilarityMetric::Manhattan);
}

#[test]
fn unequal_lengths_are_not_scored() {
    let mut s = sim(SimilarityMetric::Cosine);
    let _ = s.add("a", vec![1.0, 0.0], "", Default::default());
    let found = format!("{:?}", s.find_similar(&[1.0], 1));
    assert!(!found.contains("score"), "{found}");
}
