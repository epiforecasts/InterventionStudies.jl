using Documenter
using EpiBranch
using InterventionStudies

makedocs(;
    modules = [
        InterventionStudies,
        Base.get_extension(InterventionStudies, :InterventionStudiesEpiBranchExt),
    ],
    sitename = "InterventionStudies.jl",
    authors = "epiforecasts contributors",
    format = Documenter.HTML(; prettyurls = get(ENV, "CI", nothing) == "true"),
    pages = [
        "Home" => "index.md",
        "Fitting a model to a study" => "fitting.md",
        "Conditional logistic regression" => "conditional_logistic.md",
        "Extending" => "extending.md",
        "API reference" => "api.md",
    ]
)

deploydocs(;
    repo = "github.com/epiforecasts/InterventionStudies.jl",
    devbranch = "main",
    push_preview = true
)
