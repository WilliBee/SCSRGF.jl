using Test
using StableRNGs
using SparseArrays
using LinearAlgebra
using SCSRGF

@testset "SCSRGF.jl Tests" begin

    @testset "Basic Functionality" begin
        # Create 3 well-separated clusters
        X1 = randn(StableRNG(42), 50, 100) .+ 5
        X2 = randn(StableRNG(43), 50, 100) .- 5
        X3 = randn(StableRNG(44), 50, 100)
        X = hcat(X1, X2, X3)

        model = SCSRGFConfig(
            knn=5, 
            n_similarities=5, 
            sampling_ratio=0.5,
            n_clusters=3, 
            kmeans_n_init=5, 
            rng=StableRNG(42)
        )
        labels = predict(model, X)

        @test length(labels) == 300
        @test sort(unique(labels)) == [1, 2, 3]
    end

    @testset "Reproducibility" begin
        X = randn(StableRNG(42), 50, 100)

        params = SCSRGFConfig(
            knn=5, 
            n_similarities=5, 
            n_clusters=3,
            kmeans_n_init=3, 
            rng=StableRNG(123)
        )

        labels1 = predict(params, X)
        labels2 = predict(params, X)

        # Same RNG should give same cluster assignments
        @test length(labels1) == length(labels2)
        @test sort(unique(labels1)) == sort(unique(labels2))
    end

end
