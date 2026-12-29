using IRON
using Documenter
# The pages and the docstrings name the tile language as the guide uses it.
import IRON.NPUTile as nt

DocMeta.setdocmeta!(IRON, :DocTestSetup, :(using IRON); recursive = true)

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
            "guide/algorithms.md",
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
                "devdocs/internals/pass.md",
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
    push_preview = true,
)
