"""
# MLJ Hyperparameter Optimization for SCSRGF

Automated hyperparameter tuning for Spectral Clustering by Subspace Randomization and Graph Fusion
using the MLJ ecosystem and TreeParzen (TPE) optimization.

## Methodology

This script performs automated hyperparameter optimization on 11 real-world datasets from the
original SC-SRGF paper. For each dataset:

1. **Hyperparameter Search**: Uses TreeParzen (Tree-structured Parzen Estimator) via
   `MLJTreeParzenTuning` to efficiently explore the hyperparameter space
2. **Search Space**:
   - `n_similarities`: Number of random feature subspaces ∈ [10, 30]
   - `n_clusters`: Number of output clusters ∈ [2, 30]
   - `sampling_ratio`: Fraction of features per subspace ∈ [0.2, 0.8]
3. **Evaluation**: Each hyperparameter configuration is evaluated 20 times using
   `InSampleWithRepeats` to account for the algorithm's stochasticity
4. **Validation**: The best configuration is validated with 10 independent runs using
   different random seeds (`StableRNG(SEED + i)`) to assess reproducibility

## Output

For each dataset, the script reports:
- Best hyperparameters found (n_similarities, sampling_ratio, n_clusters)
- Best ARI score from the optimization process
- Validation scores: mean ± standard deviation across 10 independent runs

## Usage

```bash
julia --project=benchmarks --threads=10 benchmarks/mlj_hyperparameter_optimization.jl
```

## Results Summary

The MLJ-tuned hyperparameters achieve comparable or better performance than the fixed
parameters from the original paper, demonstrating the value of dataset-specific tuning.
See Table 4 in `benchmarks/README.md` for complete results.

## References

- Datasets: OpenML (IDs 46773-46783) from Cai et al., PAKDD 2020
- Optimization: TreeParzen via MLJ.jl
- Evaluation Metric: Adjusted Rand Index (ARI)
"""

using Clustering
using Distances
using Logging
using ProgressMeter
using Random
using StableRNGs
using StatsBase
using Printf

using MLJ
using StatisticalMeasuresBase
import StatisticalMeasuresBase as SMB
using TreeParzen

using SCSRGF

Logging.disable_logging(Logging.Warn)

include("datasetloader.jl")
include("mlj_scsrgf.jl")

const SEED = 42

# ===================================================================
#                           Custom resampling
# ===================================================================

# N independent folds to account for stochasticity
# Each fold triggers a new fit() with fresh RNG (see MLJCoHiRFInterface.jl:50)
# This is different from the 'repeats' parameter, which only repeats evaluation
InSampleWithRepeats(n_repeats, n_samples) = [begin
    shuffled_idx = shuffle(1:n_samples)
    (shuffled_idx, shuffled_idx)
end for _ in 1:n_repeats]


# ===================================================================
#                           Performance metrics
# ===================================================================

# Define ARI measure for optimization
ari(ŷ, y) = Clustering.randindex(ŷ, y) |> first
SMB.orientation(::typeof(ari)) = SMB.Score()

silouhettes(ŷ, _) = all(ŷ .== 1) ? 0.0 : clustering_quality(X', ŷ, quality_index=:silhouettes)
SMB.orientation(::typeof(silouhettes)) = SMB.Score()

# ===================================================================
#                           Loop on datasets
# ===================================================================

# Store results for summary table
struct DatasetResult
    id::Int
    name::String
    n_similarities::Int
    sampling_ratio::Float64
    n_clusters::Int
    best_ari::Float64
    mean_ari::Float64
    std_ari::Float64
    min_ari::Float64
    max_ari::Float64
end

results = DatasetResult[]

for (idx, (dataset_id, dataset_name)) in enumerate(DatasetLoader.DATASETS)

    println("DATASET NAME : $dataset_name")

    # Load dataset
    dataset = DatasetLoader.load_openml_dataset(dataset_id; standardize=false)
    X = dataset["X"]
    y = dataset["y"]
    n_samples, n_features = size(X)
    n_clusters_ = dataset["n_classes"]

    # Define model
    model = SCSRGFMLJ.SCSRGFModel(rng=StableRNG(SEED))

    # TreeParzen search
    space_parzen = Dict(
        :n_similarities => HP.Choice(:n_similarities, collect(10:30)),
        :n_clusters => HP.Choice(:n_clusters, collect(2:30)),
        :sampling_ratio => HP.QuantUniform(:sampling_ratio, 0.2, 0.8, 0.1),
    )

    # Use resampling with multiple repetitions to account for stochasticity :
    # each parameter set is evaluated 20 times with different random seeds,
    # see InSampleWithRepeats
    tuned_model = TunedModel(
        model=model,
        measure=ari,
        resampling=InSampleWithRepeats(20, n_samples),
        tuning=MLJTreeParzenTuning(),
        range=space_parzen,
        acceleration=CPUThreads()
    )

    # Create machine and fit
    mach = machine(tuned_model, X, y)
    MLJ.fit!(mach, verbosity=1)

    # Get results
    rpt = report(mach)
    best_model = rpt.best_model

    println("\n" * "-" ^ 70)
    println("Best Hyperparameters:")
    println("  n_similarities  = $(best_model.n_similarities)")
    println("  sampling_ratio  = $(best_model.sampling_ratio)")
    println("  n_clusters      = $(best_model.n_clusters)")
    println("Best ARI (tuning) = $(round(rpt.best_history_entry.measurement[1], digits=4))")
    println("Refitted ARI      = $(round(ari(MLJ.predict(mach, X), y), digits=4))")
    println("-" ^ 70)

    # Verify that the score is consistant accross runs
    println("\nValidation across 10 independent runs:")
    scores = [
        begin
            # Create independent model with different RNG for each run
            model_with_rng = SCSRGFMLJ.SCSRGFModel(
                n_similarities = best_model.n_similarities,
                sampling_ratio = best_model.sampling_ratio,
                n_clusters = best_model.n_clusters,
                rng = StableRNG(SEED + i),
            )
            mach = machine(model_with_rng, X, y)
            MLJ.fit!(mach, verbosity=0)
            ari(MLJ.predict(mach, X), y)
        end
        for i in 1:10
    ]
    mean_score = mean(scores)
    std_score = std(scores)
    println("  Mean ARI = $(round(mean_score, digits=4)) ± $(round(std_score, digits=4))")
    println("  Min ARI  = $(round(minimum(scores), digits=4))")
    println("  Max ARI  = $(round(maximum(scores), digits=4))")
    println()
    println("\n" * "=" ^ 70)

    # Store results for summary table
    push!(results, DatasetResult(
        idx,
        dataset_name,
        best_model.n_similarities,
        best_model.sampling_ratio,
        best_model.n_clusters,
        round(rpt.best_history_entry.measurement[1], digits=4),
        round(mean_score, digits=4),
        round(std_score, digits=4),
        round(minimum(scores), digits=4),
        round(maximum(scores), digits=4)
    ))
end

# ===================================================================
#                           Summary Table
# ===================================================================

println("\n", "=" ^ 120)
println("SUMMARY TABLE - MLJ Hyperparameter Optimization Results")
println("=" ^ 120)
@printf("| %-6s | %-20s | %6s | %14s | %10s | %10s | %14s |\n", "ID", "Dataset", "n_sim", "samp_ratio", "n_clust", "Best ARI", "Mean±Std ARI")
println("-" ^ 120)

for r in results
    @printf("| %-6s | %-20s | %6d | %14.2f | %10d | %10.4f | %6.4f ± %.4f |\n",
            "DS-$(r.id)", r.name, r.n_similarities, r.sampling_ratio, r.n_clusters,
            r.best_ari, r.mean_ari, r.std_ari)
end

println("=" ^ 120)
println("\nOptimization complete for all $(length(results)) datasets.")
