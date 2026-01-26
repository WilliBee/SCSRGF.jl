# ===================================================================
#                           MLJ Interface Module
# ===================================================================

module SCSRGFMLJ

using Random
using Distances
using SCSRGF
import MLJModelInterface
import MLJModelInterface: @mlj_model

const MMI = MLJModelInterface

@mlj_model mutable struct SCSRGFModel <: MMI.Deterministic
    n_clusters::Int = 8::(1 ≤ _ ≤ 20)
    knn::Int = 5::(1 ≤ _ ≤ 50)
    n_similarities::Int = 20::(1 ≤ _ ≤ 100)
    fusion_max_iter::Int = 20::(1 ≤ _ ≤ 100)
    sampling_ratio::Float64 = 0.5::(0.01 ≤ _ ≤ 1.0)
    kmeans_n_init::Int = 10::(1 ≤ _ ≤ 50)
    kmeans_max_iter::Int = 500::(100 ≤ _ ≤ 1000)
    rng = Random.GLOBAL_RNG
end

function MMI.fit(model::SCSRGFModel, _verbosity::Int, _X, _y=nothing)
    # Create config with MLJ parameters
    config = SCSRGFConfig(
        knn = model.knn,
        n_similarities = model.n_similarities,
        fusion_max_iter = model.fusion_max_iter,
        sampling_ratio = model.sampling_ratio,
        n_clusters = model.n_clusters,
        kmeans_n_init = model.kmeans_n_init,
        kmeans_max_iter = model.kmeans_max_iter,
        rng = model.rng
    )

    # Store config and metric for prediction
    fitresult = (config, Euclidean())
    cache = nothing
    report = (
        n_clusters = model.n_clusters,
        knn = model.knn,
        n_similarities = model.n_similarities
    )

    return fitresult, cache, report
end

# Run SCSRGF clustering on input data
function MMI.predict(::SCSRGFModel, fitresult, Xnew)
    (config, metric) = fitresult
    Xarray = MMI.matrix(Xnew')
    result =  SCSRGF.predict(config, Xarray; metric = metric)
    return result
end

end  # module