function while_upto!(a::Buf, b::Buf)
    n = Int(a[1])
    i = 1
    while i <= n
        b[i] = Int32(1)
        i += 1
    end
    return nothing
end

function while_sum!(a::Buf, b::Buf)
    n, i, s = Int(a[1]), 1, Int32(0)
    while i <= n
        s += a[i]
        i += 1
    end
    b[1] = s
    return nothing
end

# Only i goes around the back edge. The condition also forwards i² to the
# body and the loop results, so the kernel can read the final square.
function square_ceiling!(a::Buf, b::Buf)
    n = a[1]
    i = Int32(0)
    local x
    while true
        x = i * i
        x < n || break
        i += Int32(1)
    end
    b[1] = x
    return nothing
end

function last_step!(a::Buf, b::Buf)
    for i in (typemax(Int) - 9):3:typemax(Int)
        b[i - (typemax(Int) - 10)] = Int32(1)
    end
    return nothing
end

function last_step32!(a::Buf, b::Buf)
    for i in (typemax(Int32) - Int32(9)):Int32(3):typemax(Int32)
        b[Int(i - (typemax(Int32) - Int32(10)))] = Int32(1)
    end
    return nothing
end

@testset "runtime while bounds" begin
    @test occursin("scf.while", lower(while_upto!, Tuple{Buf, Buf}))
    for n in (-1, 0, 1, 5, 1024)
        a = Int32[n; 2:1024]
        b = zero(a)
        run_kernel(while_upto!, Tuple{Buf, Buf}, a, b)
        @test b == Int32[i <= n for i in 1:1024]
        fill!(b, 0)
        run_kernel(while_sum!, Tuple{Buf, Buf}, a, b)
        @test b == Int32[sum(a[1:n]); zeros(Int32, 1023)]
    end
    for (n, square) in ((0, 0), (1, 1), (5, 9), (1024, 1024))
        a = Int32[n; 2:1024]
        b = zero(a)
        run_kernel(square_ceiling!, Tuple{Buf, Buf}, a, b)
        @test b[1] == square
    end
end

@testset "inclusive final step at typemax" begin
    for f in (last_step!, last_step32!)
        a = zeros(Int32, 1024)
        b = zero(a)
        run_kernel(f, Tuple{Buf, Buf}, a, b)
        @test b == Int32[i in 1:3:10 for i in 1:1024]
    end
end
