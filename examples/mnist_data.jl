# The MNIST handwritten digits: 60000 training and 10000 test images of 28 x 28
# pixels with their labels, downloaded once into a cache directory as the four
# gzipped IDX files of the original distribution and checked against their
# SHA-256 hashes every time they are read.

using Downloads: Downloads
using SHA: sha256
using CodecZlib: GzipDecompressor

# Mirrors of the original files, tried in this order.
const MNIST_MIRRORS = (
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
)

# The files and their SHA-256 hashes.
const MNIST_FILES = (
    train_x = (
        "train-images-idx3-ubyte.gz",
        "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    ),
    train_y = (
        "train-labels-idx1-ubyte.gz",
        "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    ),
    test_x = (
        "t10k-images-idx3-ubyte.gz",
        "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    ),
    test_y = (
        "t10k-labels-idx1-ubyte.gz",
        "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
    ),
)

# The directory the dataset and the trained parameters are kept in:
# `IRON_MNIST_CACHE` if set, a directory under the home directory otherwise.
function mnist_cache()
    dir = get(ENV, "IRON_MNIST_CACHE", joinpath(homedir(), ".cache", "IRON.jl", "mnist"))
    return mkpath(dir)
end

file_sha256(path) = bytes2hex(open(sha256, path))

# The path of `file` in `dir`, downloaded from the first mirror that delivers it
# if it is not there. A file whose hash is not `hash` is an error, whether it
# was in `dir` or has just been downloaded.
function mnist_file(dir, file, hash)
    path = joinpath(dir, file)
    if isfile(path)
        actual = file_sha256(path)
        actual == hash || error(
            "$path has the SHA-256 hash $actual, expected $hash; delete the file \
            to download it again"
        )
        return path
    end
    partial = path * ".part"
    failures = String[]
    for mirror in MNIST_MIRRORS
        url = mirror * file
        try
            Downloads.download(url, partial)
        catch err
            err isa Downloads.RequestError || rethrow()
            push!(failures, "$url: $(err.message)")
            continue
        end
        actual = file_sha256(partial)
        if actual != hash
            rm(partial)
            error("the file downloaded from $url has the SHA-256 hash $actual, expected $hash")
        end
        mv(partial, path)
        return path
    end
    rm(partial; force = true)
    error("could not download $file:\n  " * join(failures, "\n  "))
end

# The contents of a gzipped IDX file of unsigned bytes: its dimensions, which
# follow the magic number as big-endian 32-bit integers, and the data after them.
function read_idx(path, magic, ndims)
    bytes = transcode(GzipDecompressor, read(path))
    header = 4 * (1 + ndims)
    length(bytes) >= header || error("$path: $(length(bytes)) bytes are too few for an IDX header")
    word(i) = Int(ntoh(only(reinterpret(UInt32, bytes[(4i - 3):(4i)]))))
    word(1) == magic || error("$path: the magic number is $(word(1)), expected $magic")
    dims = ntuple(i -> word(i + 1), ndims)
    length(bytes) == header + prod(dims) || error(
        "$path: $(length(bytes) - header) bytes of data, expected $(prod(dims)) for \
        the dimensions $dims"
    )
    return dims, bytes[(header + 1):end]
end

# Images as a `(28, 28, N)` array of `UInt8`. A file holds each image row by
# row, so the first index is the column of a pixel and the second its row.
function read_images(path, count)
    (n, rows, columns), pixels = read_idx(path, 2051, 3)
    (n, rows, columns) == (count, 28, 28) || error(
        "$path: $n images of $rows x $columns pixels, expected $count of 28 x 28"
    )
    return reshape(pixels, columns, rows, n)
end

# Labels as a vector of `UInt8`, the digits 0 to 9.
function read_labels(path, count)
    (n,), labels = read_idx(path, 2049, 1)
    n == count || error("$path: $n labels, expected $count")
    all(<=(9), labels) || error("$path: labels up to $(maximum(labels)), expected 0 to 9")
    return labels
end

"""
    load_mnist(; dir = mnist_cache())

The MNIST dataset as `(; train_x, train_y, test_x, test_y)`: the images as
`UInt8` arrays of size `(28, 28, 60000)` and `(28, 28, 10000)`, indexed by
column, row and image, and the labels as vectors of `UInt8` from 0 to 9. The
files are downloaded into `dir` unless they are there.
"""
function load_mnist(; dir = mnist_cache())
    path(name) = mnist_file(dir, MNIST_FILES[name]...)
    return (
        train_x = read_images(path(:train_x), 60000),
        train_y = read_labels(path(:train_y), 60000),
        test_x = read_images(path(:test_x), 10000),
        test_y = read_labels(path(:test_y), 10000),
    )
end
