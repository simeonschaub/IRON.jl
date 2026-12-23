using IRON
using Documenter
# The pages and the docstrings name the tile language as the guide uses it.
import IRON.NPUTile as nt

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
internal(x) = !(x isa Union{Function, Type}) || parentmodule(x) in (IRON, IRON.NPUTile)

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
            "guide/npu.md",
            "guide/arrays.md",
            "guide/fuse.md",
            "guide/tile-kernels.md",
            "guide/lowering.md",
            "guide/low-precision.md",
            "guide/convolutions.md",
            "guide/transformer.md",
            "guide/performance.md",
            "guide/troubleshooting.md",
            "Low-level designs" => [
                "guide/kernels.md",
                "guide/designs.md",
            ],
        ],
        "API reference" => [
            "api/index.md",
            "api/arrays.md",
            "api/tile-kernels.md",
            "api/kernels.md",
            "api/designs.md",
        ],
        "Developer documentation" => [
            "devdocs/pipeline.md",
            "devdocs/dialect.md",
            "devdocs/tile-kernels.md",
            "devdocs/extending.md",
            "Internals" => [
                "devdocs/internals/index.md",
                "devdocs/internals/compiler.md",
                "devdocs/internals/dataflow.md",
                "devdocs/internals/fusion.md",
                "devdocs/internals/linalg.md",
                "devdocs/internals/conv.md",
                "devdocs/internals/tile.md",
                "devdocs/internals/runtime.md",
            ],
        ],
    ],
)

deploydocs(;
    repo = "github.com/simeonschaub/IRON.jl",
    devbranch = "main",
)
