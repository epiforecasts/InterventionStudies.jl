using Documenter
using DocumenterCitations
using EpiBranch
using InterventionStudies

include("authoryear_initials.jl")

bib = CitationBibliography(
    joinpath(@__DIR__, "src", "refs.bib"); style = :authoryear_initials
)

makedocs(;
    modules = [
        InterventionStudies,
        Base.get_extension(InterventionStudies, :InterventionStudiesEpiBranchExt),
    ],
    sitename = "InterventionStudies.jl",
    authors = "epiforecasts contributors",
    format = Documenter.HTML(; prettyurls = get(ENV, "CI", nothing) == "true"),
    plugins = [bib],
    pages = [
        "Home" => "index.md",
        "Planning and analysing a study" => "planning.md",
        "Fitting a model to a study" => "fitting.md",
        "Conditional logistic regression" => "conditional_logistic.md",
        "Extending" => "extending.md",
        "API reference" => "api.md",
        "References" => "references.md",
    ]
)

deploydocs(;
    repo = "github.com/epiforecasts/InterventionStudies.jl",
    devbranch = "main",
    push_preview = true
)
