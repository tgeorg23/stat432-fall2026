---
name: clustering-report
description: Select a clustering method for a tabular dataset, compare several algorithms, and write a one-page report. Invoke manually with the dataset and feature columns only.
disable-model-invocation: true
---

# Clustering report

Run only when explicitly invoked. Use only the data and columns the user supplies; do not invent variables or use labels during fitting.

1. Standardize all numeric features unless the user explicitly requests otherwise.
2. Try at least three clustering methods: K-means, hierarchical clustering, and spectral clustering. For each method, evaluate a small grid of cluster counts such as 2 through 6.
3. Compare methods with silhouette score as the main metric and Calinski-Harabasz or a similar separation measure as a secondary check. Prefer the simplest interpretable solution with the clearest separation.
4. Use PCA or another low-dimensional embedding only for visualization; the embedding itself is not the clustering method.
5. Briefly mention the other methods considered in the final report to justify the choice, but present clustering results from only the single selected method.
6. Keep the final report to one printed page with all text, figures, and tables included. Summarize the data, methods, final model choice, interpretation, and limitations in a concise format.
7. If labels are available, use them only after fitting to interpret the clusters, not to train or choose the clusters.
8. State the main findings and the key limitations, including sensitivity to preprocessing, cluster count, and sample size.
