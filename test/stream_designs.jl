# Designs for the tests of asynchronous launches, for `stream.jl` and the processes
# it starts: `b = f.(a)` over 1024 `Int32`, of which `steps` takes long.

using IRON

const StreamBuf = Tile{Int32, Tuple{1024}}

add_one(x) = x + Int32(1)
add_two(x) = x + Int32(2)
function steps(x)
    for _ in 1:256
        x = x * Int32(3) + Int32(1)
    end
    return x
end

const STREAM_FUNCTIONS = (; one = add_one, two = add_two, long = steps)

# The kernel that computes `f` of every element.
elementwise(f::F) where {F} = function (a, b)
    for i in 1:1024
        b[i] = f(a[i])
    end
    return nothing
end

function stream_program(f)
    of_in, of_out = ObjectFifo{StreamBuf}("in"), ObjectFifo{StreamBuf}("out")
    rt = Runtime()
    start!(rt, Worker(elementwise(f), [consumer(of_in), producer(of_out)]))
    fill!(rt, producer(of_in), 1)
    drain!(rt, consumer(of_out), 2)
    return Program(npu2, rt, [StreamBuf, StreamBuf])
end
stream_design(f) = IRON.compile(stream_program(f))
