module SCSRGF

using Base.Threads
using Distances
using Random
using SparseArrays
using Statistics

using AffinityMatrixFusion: snf!
using KNNAdjacency
using SpectralClustering
using SpectralClustering: assignments

export SCSRGFConfig, predict

"""
    SCSRGFConfig

Configuration for Spectral Clustering by Subspace Randomization and Graph Fusion.

# Fields
- `knn::Int=5`: Number of nearest neighbors for KNN graphs
- `n_similarities::Int=20`: Number of random feature subspaces to generate
- `fusion_max_iter::Int=20`: Maximum iterations for similarity network fusion
- `sampling_ratio::Float64=0.5`: Fraction of features to sample per subspace (∈ (0, 1])
- `n_clusters::Int=8`: Number of output clusters
- `kmeans_n_init::Int=10`: Number of k-means initializations
- `kmeans_max_iter::Int=500`: Maximum k-means iterations per initialization
- `rng::AbstractRNG=Random.GLOBAL_RNG`: Random number generator for reproducibility

# Example
```
using SCSRGF
using StableRNGs

config = SCSRGFConfig(knn=5, n_clusters=8, rng=StableRNG(42))
labels = predict(config, X)
```
"""
Base.@kwdef struct SCSRGFConfig
    knn::Int = 5
    n_similarities::Int = 20
    fusion_max_iter::Int = 20
    sampling_ratio::Float64 = 0.5
    n_clusters::Int = 8
    kmeans_n_init::Int = 10
    kmeans_max_iter::Int = 500
    rng::AbstractRNG = Random.GLOBAL_RNG

    # Use inner constructor for parameters validation
    function SCSRGFConfig(knn, n_similarities, fusion_max_iter, sampling_ratio,
                          n_clusters, kmeans_n_init, kmeans_max_iter, rng)
        
        knn < 1 && throw(ArgumentError("knn must be >= 1, got $knn"))
        n_similarities < 1 && throw(ArgumentError("n_similarities must be >= 1, got $n_similarities"))
        fusion_max_iter < 1 && throw(ArgumentError("fusion_max_iter must be >= 1, got $fusion_max_iter"))
        !(0 < sampling_ratio ≤ 1) && throw(ArgumentError("sampling_ratio must be in (0, 1], got $sampling_ratio"))
        n_clusters < 1 && throw(ArgumentError("n_clusters must be >= 1, got $n_clusters"))
        kmeans_n_init < 1 && throw(ArgumentError("kmeans_n_init must be >= 1, got $kmeans_n_init"))
        kmeans_max_iter < 1 && throw(ArgumentError("kmeans_max_iter must be >= 1, got $kmeans_max_iter"))

        new(knn, n_similarities, fusion_max_iter, sampling_ratio,
            n_clusters, kmeans_n_init, kmeans_max_iter, rng)
    end
end

"""
    predict(params::SCSRGFConfig, X::AbstractMatrix)

Apply SC-SRGF clustering to data `X` and return cluster labels.

# Algorithm
1. Generate random feature subspaces via subspace randomization
2. Build KNN similarity graphs for each subspace
3. Fuse graphs using similarity network fusion
4. Extract clusters via spectral clustering

# Arguments
- `params::SCSRGFConfig`: Algorithm configuration
- `X::AbstractMatrix`: Data matrix (features × samples)
- `metric::PreMetric=Euclidean()`: Distance metric for KNN

# Returns
- `Vector{Int}`: Cluster labels for each sample (1 to n_clusters)

# Example
```
config = SCSRGFConfig(knn=5, n_clusters=8)
labels = predict(config, randn(100, 1000))  # 100 features, 1000 samples
```
"""
function predict(
    params::SCSRGFConfig, 
    X::AbstractMatrix{T}; 
    metric::PreMetric=Euclidean()
    ) where T
    
    d, n = size(X)

    # Input validation
    params.knn > n && throw(ArgumentError("knn ($(params.knn)) cannot exceed number of samples ($n)"))

    n_clusters = min(params.n_clusters, n)

    # Subspace Randomization
    n_features = max(Int(floor(d * params.sampling_ratio)), 1)
    view_idxs = [randperm(params.rng, d)[1:n_features] 
                 for _ in 1:params.n_similarities]

    # Allocate arrays to avoid thread-unsafe push!
    similarities = Vector{SparseMatrixCSC{T}}(undef, params.n_similarities)

    # Allocate buffers (see KNNAdjacency.jl's documentation)
    workspace = KNNBuffer(n, n, params.knn + 1, T)
    distances = Matrix{eltype(X)}(undef, n, n)
    matrix_buff = SparseBuffer(n, params.knn, eltype(X))

    # Build KNN similarity matrices (allknn! is multithreaded)
    for (i, view_idx) in enumerate(view_idxs)
        X_view = X[view_idx, :]
        idxs, dists = allknn!(
            workspace, 
            distances, 
            X_view, 
            params.knn, 
            metric=metric)
        similarities[i] = build_adjacency_matrix!(matrix_buff, idxs, dists)
        similarities[i].nzval .= exp.(-similarities[i].nzval ./ (2 * mean(distances)))
    end

    # Similarity Network Fusion
    fused_similarity = snf!(
        similarities, 
        params.knn, 
        t=params.fusion_max_iter, 
        alpha=1.0)

    # Spectral Clustering
    result = clusterize(
        NgLaplacian(n_clusters), 
        KMeansClusterizer(
            n_clusters, 
            :kmpp, 
            params.kmeans_max_iter, 
            params.kmeans_n_init
            ), 
        fused_similarity
        )
    labels = assignments(result)

    return labels
end

end
