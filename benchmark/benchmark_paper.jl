using SCSRGF
using Clustering
using BenchmarkTools
using StableRNGs
using CategoricalArrays
using Printf
using Statistics
using OpenML
using Random
using Distances
using Statistics
using DataFrames
using ScientificTypes
using CategoricalArrays

const SEED = 15

println("=" ^ 80)
println("SCSR-GF Benchmark: Julia Clustering Algorithms Comparison")
println("=" ^ 80)

function load_openml_dataset(id::Int; standardize::Bool=false)
    df = OpenML.load(id) |> DataFrame
    df = coerce(df, autotype(df))

    # Find target column by looking for common names
    target_col = findfirst(c -> lowercase(String(c)) in ["target", "label", "class", "y"], names(df))

    X = Matrix{Float64}(df[:, Not(target_col)])
    y = categorical(df[:, target_col]) .|> levelcode

    # Standardize if requested
    if standardize
        X = (X .- mean(X, dims=2)) ./ max.(std(X, dims=2), 1e-8)
    end

    d, n = size(X)
    n_classes = length(unique(y))

    Dict(
        "X" => X,
        "y" => y,
        "n_samples" => n,
        "n_features" => d,
        "n_classes" => n_classes
    )
end

function adjusted_rand_index(labels1, labels2)
    ari, _ = randindex(labels1, labels2)
    return ari
end

function run_kmeans(X, n_clusters; rng=StableRNG(SEED), n_init=10, max_iter=500)
    best_cost = Inf
    best_result = nothing

    for _ in 1:n_init
        result = kmeans(X, n_clusters;
            init=:kmpp,
            maxiter=max_iter,
            rng=rng)
        if result.totalcost < best_cost
            best_cost = result.totalcost
            best_result = result
        end
    end

    return assignments(best_result)
end

function run_kmedoids(X, n_clusters; rng=StableRNG(SEED), n_init=10, max_iter=500)
    # Compute pairwise distance matrix
    dist_matrix = pairwise(SqEuclidean(), X; dims=2)

    best_cost = Inf
    best_result = nothing

    for _ in 1:n_init
        result = kmedoids(dist_matrix, n_clusters;
            init=:kmpp,
            maxiter=max_iter)
        if result.totalcost < best_cost
            best_cost = result.totalcost
            best_result = result
        end
    end

    return assignments(best_result)
end

function run_scsrgf(X, n_clusters; knn=5, n_similarities=20, sampling_ratio=0.5,
                     rng=StableRNG(SEED), n_init=10, max_iter=500)
    config = SCSRGFConfig(
        knn=knn,
        n_similarities=n_similarities,
        n_clusters=n_clusters,
        sampling_ratio=sampling_ratio,
        kmeans_n_init=n_init,
        kmeans_max_iter=max_iter,
        rng=rng
    )
    return predict(config, X)
end

# Dataset configurations: (dataset_id, name, n_clusters, n_sim, sampling_ratio)
DATASETS = [
    (46775, "Armstrong-2002-v1"),
    (46778, "Chowdary-2006"),
    (46780, "Golub-1999-v2"),
    (46773, "ALIZADEH-2000-V2"),
    (46774, "ALIZADEH-2000-V3"),
    (46776, "Bittner-2000"),
    (46777, "Bredel-2005"),
    (46779, "GARBER-2001"),
    (46781, "Khan-2001"),
    (46782, "Binary-Alpha (BA)"),
    (46783, "COIL-20"),   
]

results = []

for (dataset_id, dataset_name) in DATASETS
    n_sim = 20
    sampling_ratio = 0.5

    println("\n", "=" ^ 80)
    println("Dataset ID: $dataset_id - $dataset_name")
    println("=" ^ 80)

    # Load dataset
    dataset = load_openml_dataset(dataset_id; standardize=false)

    # Get data in correct format (features × samples)
    X = dataset["X"]'
    y = dataset["y"]
    d, n = size(X)

    n_clusters = dataset["n_classes"]

    println("\nDataset Info:")
    println("  Shape: $d features × $n samples")
    println("  Classes: ", dataset["n_classes"])

    # Determine K based on dataset size
    K = min(5, n - 1)

    algorithms = []

    # =====================================================================
    # K-means
    # =====================================================================
    println("\n🔵 K-means:")
    times_km = Float64[]
    aris_km = Float64[]
    nmis_km = Float64[]
    for i in 1:20
        t = @elapsed labels = run_kmeans(X, n_clusters;
            rng=StableRNG(SEED + i),
            n_init=10,
            max_iter=500)
        ari = adjusted_rand_index(y, labels)
        nmi = mutualinfo(y, labels; normed=true)
        push!(times_km, t)
        push!(aris_km, ari)
        push!(nmis_km, nmi)
        println("  Run $i: ARI=", round(ari, digits=3), ", NMI=", round(nmi, digits=3), ", Time=", round(t*1000, digits=2), " ms")
    end
    km_mean_ari = mean(aris_km)
    km_std_ari = std(aris_km)
    km_mean_nmi = mean(nmis_km)
    km_std_nmi = std(nmis_km)
    km_mean_time = mean(times_km) * 1000
    km_std_time = std(times_km) * 1000
    println("  Mean ARI: ", round(km_mean_ari, digits=3), " ± ", round(km_std_ari, digits=3))
    println("  Mean NMI: ", round(km_mean_nmi, digits=3), " ± ", round(km_std_nmi, digits=3))
    println("  Mean Time: ", round(km_mean_time, digits=2), " ± ", round(km_std_time, digits=2), " ms")

    push!(algorithms, ("K-means", km_mean_ari, km_std_ari, km_mean_nmi, km_std_nmi, km_mean_time, km_std_time))

    # =====================================================================
    # K-medoids
    # =====================================================================
    println("\n🟢 K-medoids:")
    times_kmd = Float64[]
    aris_kmd = Float64[]
    nmis_kmd = Float64[]
    for i in 1:20
        t = @elapsed labels = run_kmedoids(X, n_clusters;
            rng=StableRNG(SEED + i),
            n_init=10,
            max_iter=500)
        ari = adjusted_rand_index(y, labels)
        nmi = mutualinfo(y, labels; normed=true)
        push!(times_kmd, t)
        push!(aris_kmd, ari)
        push!(nmis_kmd, nmi)
        println("  Run $i: ARI=", round(ari, digits=3), ", NMI=", round(nmi, digits=3), ", Time=", round(t*1000, digits=2), " ms")
    end
    kmd_mean_ari = mean(aris_kmd)
    kmd_std_ari = std(aris_kmd)
    kmd_mean_nmi = mean(nmis_kmd)
    kmd_std_nmi = std(nmis_kmd)
    kmd_mean_time = mean(times_kmd) * 1000
    kmd_std_time = std(times_kmd) * 1000
    println("  Mean ARI: ", round(kmd_mean_ari, digits=3), " ± ", round(kmd_std_ari, digits=3))
    println("  Mean NMI: ", round(kmd_mean_nmi, digits=3), " ± ", round(kmd_std_nmi, digits=3))
    println("  Mean Time: ", round(kmd_mean_time, digits=2), " ± ", round(kmd_std_time, digits=2), " ms")

    push!(algorithms, ("K-medoids", kmd_mean_ari, kmd_std_ari, kmd_mean_nmi, kmd_std_nmi, kmd_mean_time, kmd_std_time))

    # =====================================================================
    # SCSR-GF
    # =====================================================================
    println("\n🔶 SCSR-GF:")
    times_scsrgf = Float64[]
    aris_scsrgf = Float64[]
    nmis_scsrgf = Float64[]
    for i in 1:20
        t = @elapsed labels = run_scsrgf(X, n_clusters;
            knn=K,
            n_similarities=n_sim,
            sampling_ratio=sampling_ratio,
            rng=StableRNG(SEED + i),
            n_init=10,
            max_iter=500)
        ari = adjusted_rand_index(y, labels)
        nmi = mutualinfo(y, labels; normed=true)
        push!(times_scsrgf, t)
        push!(aris_scsrgf, ari)
        push!(nmis_scsrgf, nmi)
        println("  Run $i: ARI=", round(ari, digits=3), ", NMI=", round(nmi, digits=3), ", Time=", round(t*1000, digits=2), " ms")
    end
    scsrgf_mean_ari = mean(aris_scsrgf)
    scsrgf_std_ari = std(aris_scsrgf)
    scsrgf_mean_nmi = mean(nmis_scsrgf)
    scsrgf_std_nmi = std(nmis_scsrgf)
    scsrgf_mean_time = mean(times_scsrgf) * 1000
    scsrgf_std_time = std(times_scsrgf) * 1000
    println("  Mean ARI: ", round(scsrgf_mean_ari, digits=3), " ± ", round(scsrgf_std_ari, digits=3))
    println("  Mean NMI: ", round(scsrgf_mean_nmi, digits=3), " ± ", round(scsrgf_std_nmi, digits=3))
    println("  Mean Time: ", round(scsrgf_mean_time, digits=2), " ± ", round(scsrgf_std_time, digits=2), " ms")

    push!(algorithms, ("SCSR-GF", scsrgf_mean_ari, scsrgf_std_ari, scsrgf_mean_nmi, scsrgf_std_nmi, scsrgf_mean_time, scsrgf_std_time))

    # =====================================================================
    # Comparison Table
    # =====================================================================
    println("\n📊 Algorithm Comparison:")
    println(@sprintf("%-15s %10s %10s %10s", "Algorithm", "ARI", "NMI", "Time (ms)"))
    println("-" ^ 50)
    for (name, ari, ari_std, nmi, nmi_std, time, time_std) in algorithms
        println(@sprintf("%-15s %10.3f ± %.3f %10.3f ± %.3f %10.2f ± %.2f",
                name, ari, ari_std, nmi, nmi_std, time, time_std))
    end

    push!(results, (
        dataset_id=dataset_id,
        dataset_name=dataset_name,
        n_samples=n,
        n_features=d,
        n_clusters_true=dataset["n_classes"],
        km_ari=km_mean_ari,
        km_nmi=km_mean_nmi,
        km_time=km_mean_time,
        kmd_ari=kmd_mean_ari,
        kmd_nmi=kmd_mean_nmi,
        kmd_time=kmd_mean_time,
        scsrgf_ari=scsrgf_mean_ari,
        scsrgf_nmi=scsrgf_mean_nmi,
        scsrgf_time=scsrgf_mean_time,
    ))
end

# Summary
println("\n", "=" ^ 80)
println("SUMMARY: Algorithm Comparison Across Datasets")
println("=" ^ 80)

if !isempty(results)
    println("\n", @sprintf("%-20s %8s %8s %12s %12s %12s",
            "Dataset", "Samples", "Features", "K-means ARI", "K-med ARI", "SCSR-GF ARI"))
    println("-" ^ 80)

    for r in results
        name_short = r.dataset_name[1:min(20, length(r.dataset_name))]
        println(@sprintf("%-20s %8d %8d %12.3f %12.3f %12.3f",
                name_short, r.n_samples, r.n_features,
                r.km_ari, r.kmd_ari, r.scsrgf_ari))
    end

    println("\n", @sprintf("%-20s %8s %8s %12s %12s %12s",
            "Dataset", "Samples", "Features", "K-means NMI", "K-med NMI", "SCSR-GF NMI"))
    println("-" ^ 80)

    for r in results
        name_short = r.dataset_name[1:min(20, length(r.dataset_name))]
        println(@sprintf("%-20s %8d %8d %12.3f %12.3f %12.3f",
                name_short, r.n_samples, r.n_features,
                r.km_nmi, r.kmd_nmi, r.scsrgf_nmi))
    end

    println("\n", @sprintf("%-20s %12s %12s %12s",
            "Dataset", "KM Time", "KMD Time", "SCSR-GF Time"))
    println("-" ^ 80)

    for r in results
        name_short = r.dataset_name[1:min(20, length(r.dataset_name))]
        println(@sprintf("%-20s %10.2f ms %10.2f ms %10.2f ms",
                name_short, r.km_time, r.kmd_time, r.scsrgf_time))
    end

    # Compute overall statistics
    println("\n", "=" ^ 80)
    println("Overall Statistics:")
    println("  Mean ARI - K-means:   ", round(mean([r.km_ari for r in results]), digits=3))
    println("  Mean ARI - K-medoids:", round(mean([r.kmd_ari for r in results]), digits=3))
    println("  Mean ARI - SCSR-GF:  ", round(mean([r.scsrgf_ari for r in results]), digits=3))
    println("  Mean NMI - K-means:   ", round(mean([r.km_nmi for r in results]), digits=3))
    println("  Mean NMI - K-medoids:", round(mean([r.kmd_nmi for r in results]), digits=3))
    println("  Mean NMI - SCSR-GF:  ", round(mean([r.scsrgf_nmi for r in results]), digits=3))
    println("  Mean Time - K-means:  ", round(mean([r.km_time for r in results]), digits=2), " ms")
    println("  Mean Time - K-medoids:", round(mean([r.kmd_time for r in results]), digits=2), " ms")
    println("  Mean Time - SCSR-GF: ", round(mean([r.scsrgf_time for r in results]), digits=2), " ms")

    # Find best algorithm per dataset
    println("\n", "=" ^ 80)
    println("Best Algorithm per Dataset (by ARI):")
    for r in results
        best_ari = max(r.km_ari, r.kmd_ari, r.scsrgf_ari)
        best_name = if best_ari == r.km_ari
            "K-means"
        elseif best_ari == r.kmd_ari
            "K-medoids"
        else
            "SCSR-GF"
        end
        name_short = r.dataset_name[1:min(25, length(r.dataset_name))]
        println(@sprintf("  %-25s: %s (ARI=%.3f)", name_short, best_name, best_ari))
    end
end

println("\n", "=" ^ 80)
println("Benchmark completed!")
println("=" ^ 80)
