using IRON
using Documenter

DocMeta.setdocmeta!(IRON, :DocTestSetup, :(using IRON); recursive = true)

# The docstrings go on two pages, one page of all of them being too large: those
# of kernels and designs (`src/device`, `src/compiler`) and those of arrays,
# products and the runtime (the rest of `src`). The paths are absolute, as
# `@autodocs` takes any file whose path ends in one of them.
const SRC = joinpath(dirname(@__DIR__), "src")
const SOURCES = [joinpath(dir, f) for (dir, _, fs) in walkdir(SRC) for f in fs if endswith(f, ".jl")]
const KERNEL_SOURCES = filter(f -> any(d -> startswith(f, joinpath(SRC, d)), ("device", "compiler")), SOURCES)
const ARRAY_SOURCES = setdiff(SOURCES, KERNEL_SOURCES)

makedocs(;
    modules = [IRON],
    authors = "Simeon David Schaub <simeon@schaub.rocks> and contributors",
    sitename = "IRON.jl",
    format = Documenter.HTML(;
        canonical = "https://simeonschaub.github.io/IRON.jl",
        edit_link = "main",
        assets = String[],
    ),
    pages = [
        "Home" => "index.md",
        "Arrays and products" => "arrays.md",
        "Kernels and designs" => "kernels.md",
        "Developer documentation" => [
            "devdocs/pipeline.md",
            "devdocs/dialect.md",
            "devdocs/extending.md",
        ],
    ],
)

deploydocs(;
    repo = "github.com/simeonschaub/IRON.jl",
    devbranch = "main",
)
