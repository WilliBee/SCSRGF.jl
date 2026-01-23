# SCSRGF.jl

**Spectral Clustering by Subspace Randomization and Graph Fusion** — A pure Julia implementation for clustering high-dimensional data.

## Overview

SCSRGF.jl implements the SC-SRGF algorithm proposed by Cai et al. (2020), which combines subspace randomization, K-nearest neighbor graphs, similarity network fusion, and spectral clustering to achieve robust clustering in high-dimensional spaces.

## Dependencies

The package has the following dependencies, from Julia's standard library and packages:
- `SparseArrays`
- `Random`
- `Distances`
- `Statistics`

Unregistered package (as the time of writing)
- [KNNAdjacency.jl](https://github.com/WilliBee/KNNAdjacency.jl)
- [AffinityMatrixFusion.jl](https://github.com/WilliBee/AffinityMatrixFusion.jl/)
- [SpectralClustering.jl](https://github.com/WilliBee/SpectralClustering.jl/tree/kmeansninit#)

**Note:** If you're building from source or encounter issues, you would need to manually install the unregistered dependencies before installing SCSRGF.jl

## Installation

```julia
using Pkg
Pkg.add(url="git@github.com:WilliBee/KNNAdjacency.jl.git")
Pkg.add(url="git@github.com:WilliBee/AffinityMatrixFusion.jl.git")
Pkg.add(url="git@github.com:WilliBee/SpectralClustering.jl.git", rev="kmeansninit")
Pkg.add(url="git@github.com:WilliBee/SCSRGF.jl.git")
```

## Quick Start

```julia
using SCSRGF
using StableRNGs

# Create configuration
config = SCSRGFConfig(
    knn=5,                 # Number of nearest neighbors
    n_similarities=20,     # Number of random subspaces
    sampling_ratio=0.5,    # Fraction of features per subspace
    n_clusters=8,          # Number of clusters for final clustering
    rng=StableRNG(42)      # For reproducibility
)

# Generate synthetic data (100 features × 1000 samples)
X = randn(StableRNG(42), 100, 1000)

# Fit model and predict clusters
labels = predict(config, X)

# labels is a Vector{Int} with values 1 to n_clusters
println("Cluster assignments: ", unique(labels))
```

## Algorithm

The SC-SRGF algorithm consists of four main stages:

1. **Subspace Randomization** — Randomly sample feature subsets to create multiple views of the data
2. **KNN Graph Construction** — Build k-nearest neighbor similarity graphs for each subspace
3. **Similarity Network Fusion** — Fuse all graphs into a single consensus similarity matrix
4. **Spectral Clustering** — Extract clusters via spectral embedding and k-means

This approach is particularly effective for:
- High-dimensional data (e.g., genomics, image features)
- Data with noisy or irrelevant features
- Complex cluster structures

## Usage

### Basic Usage

```julia
using SCSRGF
using Random

X = randn(100, 1000)

# Default configuration
model = SCSRGFConfig(n_clusters=3)
labels = predict(model, X)  # X: features × samples
```

### Advanced Configuration

```julia
using SCSRGF
using StableRNGs
using Distances
using Random

X = randn(100, 1000)

config = SCSRGFConfig(
    knn=10,                    # More neighbors = smoother graphs
    n_similarities=50,         # More subspaces = better feature coverage
    sampling_ratio=0.3,        # Use 30% of features per subspace
    fusion_max_iter=30,        # More fusion iterations = more converged
    n_clusters=5,
    kmeans_n_init=20,          # More k-means restarts = better clustering quality
    kmeans_max_iter=1000,
    rng=StableRNG(123)
)

# Use custom distance metric (e.g., CosineDist)
labels = predict(config, X, metric=CosineDist())
```

### Determining the Number of Clusters

For unknown `n_clusters`, use the silhouette method or eigengap heuristic:

```julia
using SCSRGF
using Clustering
using Random
using Statistics
using Distances

X = randn(100, 1000)

# Try different values of n_clusters
silhouettes_array = []
for k in 2:10
    config = SCSRGFConfig(n_clusters=k, n_similarities=10, knn=5)
    labels = predict(config, X)
    score = silhouettes(labels, X, metric=Euclidean())
    push!(silhouettes_array, mean(score))
end

best_k = argmax(silhouettes_array) + 1
```

## API Reference

### Types

```julia
SCSRGFConfig(; knn, n_similarities, fusion_max_iter, sampling_ratio,
              n_clusters, kmeans_n_init, kmeans_max_iter, rng)
```

Configuration struct for SC-SRGF clustering.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `knn` | `Int` | `5` | Number of nearest neighbors for KNN graphs |
| `n_similarities` | `Int` | `20` | Number of random feature subspaces |
| `fusion_max_iter` | `Int` | `20` | Maximum SNF fusion iterations |
| `sampling_ratio` | `Float64` | `0.5` | Fraction of features per subspace ∈ (0, 1] |
| `n_clusters` | `Int` | `8` | Number of output clusters |
| `kmeans_n_init` | `Int` | `10` | K-means initialization restarts |
| `kmeans_max_iter` | `Int` | `500` | Maximum K-means iterations |
| `rng` | `AbstractRNG` | `Random.GLOBAL_RNG` | Random number generator |

### Functions

```julia
predict(config::SCSRGFConfig, X::AbstractMatrix; metric::PreMetric=Euclidean()) -> Vector{Int}
```

Apply SC-SRGF clustering to data `X`.

**Arguments:**
- `config::SCSRGFConfig` — Algorithm configuration
- `X::AbstractMatrix` — Data matrix (features × samples)
- `metric::PreMetric` — Distance metric for KNN (default: `Euclidean()`)

**Returns:**
- `Vector{Int}` — Cluster labels (1 to `n_clusters`)

**Throws:**
- `ArgumentError` — If parameters are invalid or `knn > n_samples`

## Configuration

1. **Adjust `n_similarities`** — More subspaces improve quality but increase computation time
2. **Use `sampling_ratio`** — Smaller values (0.2-0.5) work well for very high-dimensional data
3. **Set `knn` appropriately** — Use √n_samples as a heuristic, or 5-20 for most cases
4. **Enable multi-threading** — Set `JULIA_NUM_THREADS` environment variable or launch julia with option `--threads` : `julia --threads=10` for example 
5. **Use `StableRNG`** — Faster than default RNG for reproducibility

## Benchmarks

See the `benchmark` folder for a comparison with the original paper.

## Testing

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

```bash
# Multi-threading
julia --project=. --threads=10 -e 'using Pkg; Pkg.test()'
```

## Reference and Acknowledgments

SCSRGF.jl is built from the research by Cai et al. (2020)  and we would like to warmly thank them.
If you use SCSRGF.jl in your research, please cite the original article :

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

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

### Development Setup

```bash
git clone https://github.com/WilliBee/SCSRGF.jl
cd SCSRGF.jl
julia --project=.
```

Install development dependencies:

```julia
using Pkg
Pkg.instantiate()
```

Run tests:

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

## License

MIT License — see [LICENSE](LICENSE) for details.


