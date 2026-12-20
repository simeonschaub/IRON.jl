# Files that the examples download once into a cache directory and check
# against a SHA-256 hash every time they are read.

using Downloads: Downloads
using SHA: sha256

file_sha256(path) = bytes2hex(open(sha256, path))

# The path of `file` in `dir`, downloaded from the first of `urls` that
# delivers it if it is not there. A file whose hash is not `hash` is an error,
# whether it was in `dir` or has just been downloaded; `note` is added to the
# message for a downloaded one.
function downloaded_file(dir, file, hash, urls; note = "")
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
    for url in urls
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
            error("the file downloaded from $url has the SHA-256 hash $actual, expected $hash$note")
        end
        mv(partial, path)
        return path
    end
    rm(partial; force = true)
    error("could not download $file:\n  " * join(failures, "\n  "))
end
