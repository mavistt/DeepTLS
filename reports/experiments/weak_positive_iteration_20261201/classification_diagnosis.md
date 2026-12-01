# Frozen B6 Seed42 classification diagnosis

All 73 cases are historical ensemble FN; some may be accepted by B6 Seed42, so membership does not imply this model still rejects them. The existing classifier is a single linear layer on the 256-D attention-pooled encoder output; there is no additional classifier hidden layer. Raw patch features, attention and embeddings remain on HPC. Validation class centroids are descriptive diagnostics only and never used as model inputs or fitted decision rules.

{
  "original_73_rejected": {
    "n": 73,
    "margin_mean": -1.7892254942084012,
    "p_tls_mean": 0.20891745827696606,
    "within_margin_1": 22,
    "b6_p_ge_037": 13
  },
  "reliable_positive": {
    "n": 714,
    "margin_mean": 1.9751112828819024,
    "p_tls_mean": 0.779124349831957,
    "within_margin_1": 138,
    "b6_p_ge_037": 637
  },
  "geometric_background": {
    "n": 906,
    "margin_mean": -1.5693025239075125,
    "p_tls_mean": 0.31771463512828935,
    "within_margin_1": 275,
    "b6_p_ge_037": 349
  }
}
Of the historical 73, 68/73 are closer to the geometric-background centroid than the reliable-positive centroid under normalized cosine distance. This is a descriptive embedding-space result, not proof that raw Feature evidence is absent.
