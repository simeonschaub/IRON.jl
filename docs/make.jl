using IRON
using Documenter

DocMeta.setdocmeta!(IRON, :DocTestSetup, :(using IRON); recursive = true)

# The reference of the public interface (`api/`) lists its docstrings by name.
# Those of everything else are on the pages of `devdocs/internals/`, which take
# them from the source files of each subsystem with `@autodocs` blocks that
# leave out what is public (`Public = false`) and, with `internal` as their
# filter, the methods of other modules' functions: those pages name the few
# that are internal. `sources` gives absolute paths, as `@autodocs` takes any
# file whose path ends in one of its `Pages`.
const SRC = joinpath(dirname(@__DIR__), "src")
sources(files...) = [joinpath(SRC, file) for file in files]
internal(x) = !(x isa Union{Function, Type}) || parentmodule(x) === IRON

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
        "User guide" => [
            "guide/getting-started.md",
            "guide/kernels.md",
            "guide/designs.md",
            "guide/arrays.md",
            "guide/fuse.md",
            "guide/low-precision.md",
            "guide/convolutions.md",
            "guide/performance.md",
            "guide/introspection.md",
            "guide/troubleshooting.md",
        ],
        "API reference" => [
            "api/index.md",
            "api/kernels.md",
            "api/designs.md",
            "api/arrays.md",
            "api/introspection.md",
        ],
        "Developer documentation" => [
            "devdocs/pipeline.md",
            "devdocs/dialect.md",
            "devdocs/extending.md",
            "Internals" => [
                "devdocs/internals/index.md",
                "devdocs/internals/compiler.md",
                "devdocs/internals/dataflow.md",
                "devdocs/internals/fusion.md",
                "devdocs/internals/linalg.md",
                "devdocs/internals/conv.md",
                "devdocs/internals/runtime.md",
                "devdocs/internals/introspection.md",
            ],
        ],
    ],
)

deploydocs(;
    repo = "github.com/simeonschaub/IRON.jl",
    devbranch = "main",
)
