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

# Julia's Markdown reads a span in double backticks, and text between dollar
# signs, as LaTeX. Nothing here is mathematics, so such a span is a code span
# that was written wrongly: one that contains a backtick takes three backticks.
# It also reads a name with two underscores outside of a code span as italics.
using Markdown
function latex_spans!(found, x, where)
    if x isa Markdown.LaTeX
        push!(found, where => x.formula)
    elseif x isa Union{Expr, Symbol}
        push!(found, where => "\$" * string(x))
    elseif x isa Union{AbstractVector, Tuple}
        # Italics inside a word are a name with underscores, such as that of
        # a JLL package, which belongs in a code span.
        for i in 2:length(x)
            x[i] isa Markdown.Italic && x[i - 1] isa AbstractString || continue
            isempty(x[i - 1]) || !isletter(last(x[i - 1])) && !isdigit(last(x[i - 1])) ||
                push!(found, where => "italics inside a word, after \"$(x[i - 1])\"")
        end
        foreach(y -> latex_spans!(found, y, where), x)
    elseif x isa Markdown.Table
        latex_spans!(found, x.rows, where)
    elseif parentmodule(typeof(x)) === Markdown
        for field in fieldnames(typeof(x))
            latex_spans!(found, getfield(x, field), where)
        end
    end
    return found
end
function latex_spans()
    found = Pair{String, String}[]
    for (directory, _, files) in walkdir(joinpath(@__DIR__, "src")), file in files
        endswith(file, ".md") || continue
        path = joinpath(directory, file)
        latex_spans!(found, Markdown.parse(read(path, String)), relpath(path, @__DIR__))
    end
    readme = joinpath(dirname(@__DIR__), "README.md")
    latex_spans!(found, Markdown.parse(read(readme, String)), "README.md")
    for mod in (IRON, IRON.NPUTile), (binding, docs) in Docs.meta(mod), doc in values(docs.docs)
        latex_spans!(found, Markdown.parse(join(doc.text)), "the docstring of $binding")
    end
    return found
end
let found = latex_spans()
    isempty(found) || error(
        "these spans would be rendered as LaTeX or as italics:\n" *
            join(("  $where: $span" for (where, span) in found), "\n")
    )
end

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
)
