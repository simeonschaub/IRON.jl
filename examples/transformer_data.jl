# The complete works of William Shakespeare as a sequence of characters,
# downloaded once into a cache directory as the plain text file of Project
# Gutenberg's ebook 100 and checked against its SHA-256 hash every time it is
# read.
#
# Source: https://www.gutenberg.org/files/100/100-0.txt
#
# The text is in the public domain in the United States. The header and the
# footer that Project Gutenberg adds, with its trademark license, are not used:
# only the text between the lines `*** START OF ...` and `*** END OF ...` is.
# Nothing of the text is distributed with this example.
#
# Project Gutenberg revises its files from time to time, and a revised file has
# another hash, which `text_file` reports as an error. The URL above is the
# file as the ebook's maintainers store it, which changes only when the text is
# corrected. `https://www.gutenberg.org/cache/epub/100/pg100.txt` holds the
# same text but is generated again regularly, with a header that changes.
#
# The file is data: it is read as text and never run.

using Downloads: Downloads
using SHA: sha256

const TEXT_URL = "https://www.gutenberg.org/files/100/100-0.txt"
const TEXT_FILE = "shakespeare.txt"
# The hash of the file as it was served on 2026-12-15 (5422721 bytes, last
# modified 2026-10-17).
const TEXT_SHA256 = "a023115c2d4e2ee12221bdd780fdf2ac5a864fe225948656f51f8be462c7fffb"

# The largest vocabulary: the most frequent characters of the text up to this
# number are tokens of their own.
const VOCABULARY_LIMIT = 95
# The character that stands for every other one. It is frequent enough to be
# in the vocabulary, which `load_text` checks.
const SUBSTITUTE = '?'

# The directory the text and the trained parameters are kept in:
# `IRON_TRANSFORMER_CACHE` if set, a directory under the home directory
# otherwise.
function transformer_cache()
    dir = get(
        ENV, "IRON_TRANSFORMER_CACHE", joinpath(homedir(), ".cache", "IRON.jl", "transformer"),
    )
    return mkpath(dir)
end

file_sha256(path) = bytes2hex(open(sha256, path))

# The path of the text file in `dir`, downloaded if it is not there. A file
# whose hash is not `TEXT_SHA256` is an error, whether it was in `dir` or has
# just been downloaded.
function text_file(dir)
    path = joinpath(dir, TEXT_FILE)
    if isfile(path)
        actual = file_sha256(path)
        actual == TEXT_SHA256 || error(
            "$path has the SHA-256 hash $actual, expected $TEXT_SHA256; delete the \
            file to download it again"
        )
        return path
    end
    partial = path * ".part"
    try
        Downloads.download(TEXT_URL, partial)
    catch err
        rm(partial; force = true)
        err isa Downloads.RequestError || rethrow()
        error("could not download $TEXT_URL: $(err.message)")
    end
    actual = file_sha256(partial)
    if actual != TEXT_SHA256
        rm(partial)
        error(
            "the file downloaded from $TEXT_URL has the SHA-256 hash $actual, expected \
            $TEXT_SHA256; Project Gutenberg may have revised it"
        )
    end
    mv(partial, path)
    return path
end

# The text between Project Gutenberg's start and end markers, without the
# marker lines and the blank lines around it, with `\n` as the end of a line.
function ebook_text(path)
    raw = read(path, String)
    isvalid(raw) || error("$path is not valid UTF-8")
    raw = replace(raw, "\r\n" => "\n")
    start = findfirst(r"^\*\*\* START OF [^\n]*\n"m, raw)
    start === nothing && error("$path: no line that begins with `*** START OF`")
    stop = findnext(r"^\*\*\* END OF "m, raw, last(start) + 1)
    stop === nothing && error("$path: no line that begins with `*** END OF` after the start")
    return String(strip(raw[nextind(raw, last(start)):prevind(raw, first(stop))]))
end

# The characters that are tokens: the `VOCABULARY_LIMIT` most frequent ones of
# `text`, sorted. Of characters that occur equally often, the one with the
# lower code point counts as more frequent.
function text_vocabulary(text)
    counts = Dict{Char, Int}()
    for c in text
        counts[c] = get(counts, c, 0) + 1
    end
    ranked = sort!(collect(keys(counts)); by = c -> (-counts[c], c))
    vocabulary = sort!(ranked[1:min(VOCABULARY_LIMIT, end)])
    insorted(SUBSTITUTE, vocabulary) || error(
        "the substitute character $(repr(SUBSTITUTE)) is not among the \
        $VOCABULARY_LIMIT most frequent characters of the text"
    )
    return vocabulary
end

"""
    encode(vocabulary, string)

The tokens of `string`: for each character its index in the sorted
`vocabulary`, starting at 1, and the index of `'?'` for a character that is not
in it.
"""
function encode(vocabulary::Vector{Char}, string::AbstractString)
    substitute = searchsortedfirst(vocabulary, SUBSTITUTE)
    get(vocabulary, substitute, nothing) == SUBSTITUTE || error(
        "the vocabulary lacks the substitute character $(repr(SUBSTITUTE))"
    )
    return map(collect(string)) do c
        i = searchsortedfirst(vocabulary, c)
        get(vocabulary, i, nothing) == c ? i : substitute
    end
end

"""
    decode(vocabulary, tokens)

The string whose characters are those of `vocabulary` at the indices `tokens`.
"""
decode(vocabulary::Vector{Char}, tokens::AbstractVector{<:Integer}) = String(vocabulary[tokens])

"""
    load_text(; dir = transformer_cache())

The complete works of Shakespeare as `(; text, vocabulary, train, held_out)`:
the text as a `String`, the sorted `Vector{Char}` of the characters that are
tokens, and the tokens of the first 90 % and of the last 10 % of the text as
vectors of `Int`, each the index of a character in `vocabulary`. The 95 most
frequent characters of the text are tokens of their own; the few others, some
accented letters among them, are read as `'?'`. The file is downloaded into
`dir` unless it is there.
"""
function load_text(; dir = transformer_cache())
    text = ebook_text(text_file(dir))
    vocabulary = text_vocabulary(text)
    tokens = encode(vocabulary, text)
    split = length(tokens) - length(tokens) ÷ 10
    return (; text, vocabulary, train = tokens[1:split], held_out = tokens[(split + 1):end])
end
