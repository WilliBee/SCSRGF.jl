module DatasetLoader

using OpenML
using DataFrames
using ScientificTypes
using CategoricalArrays

# Dataset configurations: (dataset_id, name)
const DATASETS = [
    (46775, "Armstrong-2002-v1"),
    # (46778, "Chowdary-2006"),
    # (46780, "Golub-1999-v2"),
    # (46773, "ALIZADEH-2000-V2"),
    # (46774, "ALIZADEH-2000-V3"),
    # (46776, "Bittner-2000"),
    # (46777, "Bredel-2005"),
    # (46779, "GARBER-2001"),
    # (46781, "Khan-2001"),
    # (46782, "Binary-Alpha (BA)"),
    # (46783, "COIL-20"),   
]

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

end