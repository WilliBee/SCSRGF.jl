# Benchmarks

Performance evaluation of **SC-SRGF** on real-world high-dimensional datasets from the original paper.

## Background

This benchmark reproduces the experimental results from:

> **Spectral Clustering by Subspace Randomization and Graph Fusion for High-Dimensional Data**
> Xiaosha Cai, Ming Li, Yuhang Guo, Xiaohua Hu, Xiaoyun Wu
> Pacific-Asia Conference on Knowledge Discovery and Data Mining (PAKDD 2020)
> [DOI: 10.1007/978-3-030-47426-3_26](https://doi.org/10.1007/978-3-030-47426-3_26)
>
> Original implementation: [https://github.com/huangdonghere/SC-SRGF](https://github.com/huangdonghere/SC-SRGF)

### Algorithm Overview

SC-SRGF addresses the challenge of clustering high-dimensional data by combining:

1. **Subspace Randomization** — Randomly samples feature subsets to create multiple data views
2. **KNN Graphs** — Builds k-nearest neighbor similarity graphs for each subspace
3. **Similarity Network Fusion (SNF)** — Fuses all graphs into a consensus similarity matrix
4. **Spectral Clustering** — Extracts clusters via spectral embedding and k-means

## Datasets

The benchmark uses 11 real-world datasets from the original paper:

| ID | OpenML ID | Dataset | Samples | Features | Classes | Domain |
|----|-----------|---------|---------|----------|---------|--------|
| DS-1 | 46775 | Armstrong-2002-v1 | 72 | 1,081 | 2 | Gene expression |
| DS-2 | 46778 | Chowdary-2006 | 104 | 182 | 2 | Gene expression |
| DS-3 | 46780 | Golub-1999-v2 | 72 | 1,868 | 2 | Gene expression |
| DS-4 | 46773 | ALIZADEH-2000-V2 | 62 | 2,093 | 3 | Gene expression |
| DS-5 | 46774 | ALIZADEH-2000-V3 | 62 | 2,091 | 4 | Gene expression |
| DS-6 | 46776 | Bittner-2000 | 38 | 2,201 | 2 | Gene expression |
| DS-7 | 46777 | Bredel-2005 | 50 | 1,739 | 3 | Gene expression |
| DS-8 | 46779 | GARBER-2001 | 66 | 4,553 | 4 | Gene expression |
| DS-9 | 46781 | Khan-2001 | 83 | 1,069 | 4 | Gene expression |
| DS-10 | 46782 | Binary-Alpha (BA) | 1,404 | 320 | 2 | Character recognition |
| DS-11 | 46783 | COIL-20 | 1,440 | 1,024 | 20 | Object recognition |

These datasets are challenging due to their high dimensionality (182–4,553 features) and small sample sizes (38–1,440 samples).

## Results

### Table 1: Clustering Performance (NMI)

Normalized Mutual Information for SC-SRGF, K-means, and K-medoids (baseline).
| ID    | Dataset           | K-means NMI   | K-medoids NMI | SC-SRGF NMI   | Paper SC-SRGF |
| ----- | ----------------- | ------------- | ------------- | ------------- | ------------- |
| DS-1  | Armstrong-2002-v1 | 0.379 ± 0.000 | 0.224 ± 0.000 | 0.343 ± 0.023 | 0.546 ± 0.117 |
| DS-2  | Chowdary-2006     | 0.123 ± 0.000 | 0.123 ± 0.000 | 0.824 ± 0.024 | 0.849 ± 0.022 |
| DS-3  | Golub-1999-v2     | 0.645 ± 0.069 | 0.474 ± 0.226 | 0.807 ± 0.042 | 0.801 ± 0.049 |
| DS-4  | ALIZADEH-2000-V2  | 0.872 ± 0.088 | 0.879 ± 0.216 | 0.978 ± 0.035 | 0.913 ± 0.000 |
| DS-5  | ALIZADEH-2000-V3  | 0.648 ± 0.061 | 0.683 ± 0.052 | 0.675 ± 0.003 | 0.626 ± 0.002 |
| DS-6  | Bittner-2000      | 0.030 ± 0.022 | 0.276 ± 0.119 | 0.025 ± 0.019 | 0.053 ± 0.003 |
| DS-7  | Bredel-2005       | 0.314 ± 0.104 | 0.423 ± 0.032 | 0.497 ± 0.000 | 0.311 ± 0.075 |
| DS-8  | GARBER-2001       | 0.152 ± 0.044 | 0.132 ± 0.012 | 0.376 ± 0.011 | 0.161 ± 0.024 |
| DS-9  | Khan-2001         | 0.559 ± 0.073 | 0.543 ± 0.111 | 0.918 ± 0.034 | 0.881 ± 0.014 |
| DS-10 | Binary-Alpha (BA) | 0.581 ± 0.010 | 0.499 ± 0.016 | 0.624 ± 0.007 | 0.613 ± 0.007 |
| DS-11 | COIL-20           | 0.776 ± 0.017 | 0.702 ± 0.015 | 0.929 ± 0.004 | 0.888 ± 0.001 |

### Table 2: Clustering Performance (ARI)

Adjusted Rand Index for SC-SRGF, K-means, and K-medoids (baseline).

| ID    | Dataset           | K-means ARI   | K-medoids ARI | SC-SRGF ARI   | Paper SC-SRGF |
| ----- | ----------------- | ------------- | ------------- | ------------- | ------------- |
| DS-1  | Armstrong-2002-v1 | 0.268 ± 0.000 | 0.017 ± 0.004 | 0.205 ± 0.040 | 0.578 ± 0.181 |
| DS-2  | Chowdary-2006     | 0.066 ± 0.000 | 0.066 ± 0.000 | 0.898 ± 0.017 | 0.916 ± 0.015 |
| DS-3  | Golub-1999-v2     | 0.613 ± 0.065 | 0.529 ± 0.278 | 0.839 ± 0.036 | 0.844 ± 0.047 |
| DS-4  | ALIZADEH-2000-V2  | 0.877 ± 0.155 | 0.878 ± 0.250 | 0.984 ± 0.025 | 0.947 ± 0.000 |
| DS-5  | ALIZADEH-2000-V3  | 0.455 ± 0.057 | 0.504 ± 0.042 | 0.465 ± 0.006 | 0.427 ± 0.005 |
| DS-6  | Bittner-2000      | 0.013 ± 0.029 | 0.180 ± 0.089 | 0.001 ± 0.017 | 0.047 ± 0.036 |
| DS-7  | Bredel-2005       | 0.302 ± 0.155 | 0.465 ± 0.037 | 0.461 ± 0.000 | 0.404 ± 0.122 |
| DS-8  | GARBER-2001       | 0.147 ± 0.066 | 0.127 ± 0.007 | 0.257 ± 0.014 | 0.128 ± 0.024 |
| DS-9  | Khan-2001         | 0.343 ± 0.082 | 0.383 ± 0.123 | 0.902 ± 0.055 | 0.860 ± 0.011 |
| DS-10 | Binary-Alpha (BA) | 0.276 ± 0.013 | 0.201 ± 0.019 | 0.329 ± 0.010 | 0.327 ± 0.008 |
| DS-11 | COIL-20           | 0.582 ± 0.035 | 0.478 ± 0.027 | 0.788 ± 0.014 | 0.744 ± 0.002 |

### Table 3: Running Time (ms)

Average execution time across 20 runs (paper and our benchmark are ran on different hardware).

| ID    | Dataset           | K-means        | K-medoids    | SC-SRGF (*)      | Paper SC-SRGF (**)|
| ----- | ----------------- | -------------- | ------------ | ---------------- | ------------- |
| DS-1  | Armstrong-2002-v1 | 50.56 ± 203.95 | 9.96 ± 3.88  | 254.74 ± 97.35   | 296           |
| DS-2  | Chowdary-2006     | 0.77 ± 0.27    | 0.29 ± 0.03  | 35.85 ± 3.89     | 734           |
| DS-3  | Golub-1999-v2     | 11.18 ± 2.12   | 0.32 ± 0.08  | 27.13 ± 3.44     | 770           |
| DS-4  | ALIZADEH-2000-V2  | 11.39 ± 1.17   | 0.31 ± 0.02  | 16.35 ± 2.96     | 298           |
| DS-5  | ALIZADEH-2000-V3  | 11.93 ± 1.29   | 0.31 ± 0.01  | 17.31 ± 3.23     | 296           |
| DS-6  | Bittner-2000      | 4.53 ± 1.34    | 0.15 ± 0.01  | 15.77 ± 7.61     | 290           |
| DS-7  | Bredel-2005       | 6.55 ± 1.18    | 0.19 ± 0.01  | 13.86 ± 3.40     | 287           |
| DS-8  | GARBER-2001       | 33.47 ± 5.46   | 0.60 ± 0.10  | 35.60 ± 5.02     | 295           |
| DS-9  | Khan-2001         | 5.25 ± 1.25    | 0.29 ± 0.04  | 26.65 ± 3.93     | 295           |
| DS-10 | Binary-Alpha (BA) | 239.17 ± 19.27 | 18.75 ± 4.60 | 2368.20 ± 43.14  | 19592         |
| DS-11 | COIL-20           | 767.06 ± 45.94 | 32.95 ± 5.79 | 2346.97 ± 104.54 | 20915         |

(*) see the `System Information` for hardware details
(**) see original paper for hardware details

## Running the Benchmarks

### Prerequisites

```julia
julia --project=benchmarks -e 'using Pkg; Pkg.instantiate()'
```

### Full Benchmark Suite

Evaluate on all 11 datasets from the original paper:

```bash
julia --project=benchmarks --threads=10 benchmarks/benchmark_paper.jl
```

## Experimental Setup

### Parameter Settings

The benchmark uses the default parameters from the original paper:

```julia
SCSRGFConfig(
    knn=5,                    # Number of nearest neighbors
    n_similarities=20,        # Number of random subspaces
    sampling_ratio=0.5,       # Fraction of features per subspace
    fusion_max_iter=20,       # SNF iterations
    n_clusters=determined_from_dataset,
    kmeans_n_init=10,         # K-means restarts
    kmeans_max_iter=500       # K-means max iterations
)
```

### Evaluation Metrics

- **ARI** (Adjusted Rand Index) — Measures similarity between predicted and true clusterings, adjusted for chance. Range: [-1, 1], where 1 is perfect.
- **NMI** (Normalized Mutual Information) — Information-theoretic measure of shared information. Range: [0, 1], where 1 is perfect.

Each algorithm is run **20 times** with different random seeds. We report mean ± standard deviation.

### Baseline Algorithms

- **K-means** — Standard Lloyd's algorithm with k-means++ initialization
- **K-medoids** — Partitioning Around Medoids (PAM) with k-means++ initialization

These provide simple baselines to demonstrate the value of the subspace-based approach.


## Addoitional Tests : MLJ Hyperparameter Optimization

Automated hyperparameter tuning using TreeParzen (TPE) optimization via the MLJ ecosystem:

```bash
julia --project=benchmarks --threads=10 benchmarks/mlj_hyperparameter_optimization.jl
```

This script performs dataset-specific hyperparameter optimization, exploring:
- `n_similarities` ∈ [10, 30]: Number of random feature subspaces
- `n_clusters` ∈ [2, 30]: Number of output clusters
- `sampling_ratio` ∈ [0.2, 0.8]: Fraction of features per subspace

Each hyperparameter configuration is evaluated 20 times to account for the algorithm's stochasticity, and the best configuration is validated with 10 independent runs.

#### Table 4: Best MLJ-Tuned Hyperparameters and ARI

| ID    | Dataset           | Paper SC-SRGF ARI   | SC-SRGF ARI (fixed params) | Best ARI (mean ± std) | n_similarities | sampling_ratio | n_clusters |
| ----- | ----------------- | ------------------- | -------------------------- | --------------------- | -------------- | -------------- | ---------- |
| DS-1  | Armstrong-2002-v1 | 0.578 ± 0.181       | 0.205 ± 0.040             | 0.304 ± 0.079         | 22             | 0.2            | 5          |
| DS-2  | Chowdary-2006     | 0.916 ± 0.015       | 0.898 ± 0.017             | 0.913 ± 0.018         | 21             | 0.8            | 2          |
| DS-3  | Golub-1999-v2     | 0.844 ± 0.047       | 0.839 ± 0.036             | 0.870 ± 0.035         | 20             | 0.8            | 3          |
| DS-4  | ALIZADEH-2000-V2  | 0.947 ± 0.000       | 0.984 ± 0.025             | 0.979 ± 0.027         | 22             | 0.5            | 3          |
| DS-5  | ALIZADEH-2000-V3  | 0.427 ± 0.005       | 0.465 ± 0.006             | 0.546 ± 0.038         | 23             | 0.6            | 5          |
| DS-6  | Bittner-2000      | 0.047 ± 0.036       | 0.001 ± 0.017             | 0.158 ± 0.048         | 18             | 0.4            | 3          |
| DS-7  | Bredel-2005       | 0.404 ± 0.122       | 0.461 ± 0.000             | 0.727 ± 0.034         | 30             | 0.6            | 2          |
| DS-8  | GARBER-2001       | 0.128 ± 0.024       | 0.257 ± 0.014             | 0.318 ± 0.021         | 11             | 0.4            | 3          |
| DS-9  | Khan-2001         | 0.860 ± 0.011       | 0.902 ± 0.055             | 0.913 ± 0.015         | 30             | 0.6            | 4          |
| DS-10 | Binary-Alpha (BA) | 0.327 ± 0.008       | 0.329 ± 0.010             | 0.317 ± 0.008         | 12             | 0.8            | 20         |
| DS-11 | COIL-20           | 0.744 ± 0.002       | 0.788 ± 0.014             | 0.800 ± 0.016         | 24             | 0.3            | 20         |

**Note:** The "Paper SC-SRGF ARI" and "SC-SRGF ARI (fixed params)" columns are reference values from Table 2, showing results from the original paper and the Julia implementation with fixed parameters, respectively.

## Citation

If you use these benchmark results, please cite the original SC-SRGF paper:

```bibtex
@inproceedings{cai2020scsrgf,
  title={Spectral clustering by subspace randomization and graph fusion for high-dimensional data},
  author={Cai, Xiaosha and Li, Ming and Guo, Yuhang and Hu, Xiaohua and Wu, Xiaoyun},
  booktitle={Pacific-Asia Conference on Knowledge Discovery and Data Mining (PAKDD)},
  pages={357--369},
  year={2020},
  publisher={Springer},
  doi={10.1007/978-3-030-47426-3_26}
}
```

## System Information

Benchmark results were obtained on:
- **Hardware**: MacBook Pro M4 (10 CPU cores / 10 GPU cores)
- **Julia**: 1.10
- **Threads**: 10 (multi-threading on 4 performance cores + 6 efficiency cores)

**Note:** The original paper was likely run on different hardware, so timing comparisons should be considered relative rather than absolute. Your results may vary depending on hardware and Julia version.
