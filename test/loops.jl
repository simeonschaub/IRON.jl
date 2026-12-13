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

function upto_n!(a::Buf, b::Buf)
    n = Int(a[1])
    for i in 1:n
        b[i] = a[i] + Int32(1)
    end
    return nothing
end

function below_n!(a::Buf, b::Buf)
    n = Int(a[1])
    for i in 0:(n - 1)
        b[i + 1] = a[i + 1] + Int32(1)
    end
    return nothing
end

function int32_m_to_n!(a::Buf, b::Buf)
    m = a[2]
    n = a[1]
    for i in m:n
        b[Int(i)] = a[Int(i)] + Int32(1)
    end
    return nothing
end

function int64_m_to_n!(a::Buf, b::Buf)
    m = Int(a[2])
    n = Int(a[1])
    for i in m:n
        b[i] = a[i] + Int32(1)
    end
    return nothing
end

function to_top!(a::Buf, b::Buf)
    n = typemax(Int) - Int(a[1])
    for i in (typemax(Int) - 3):n
        b[i - (typemax(Int) - 4)] = Int32(1)
    end
    return nothing
end

function to_top32!(a::Buf, b::Buf)
    n = a[1]
    for i in (typemax(Int32) - Int32(3)):n
        b[Int(i - (typemax(Int32) - Int32(4)))] = Int32(1)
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

@testset "computed loop bounds" begin
    ir = lower(upto_n!, Tuple{Buf, Buf})
    @test occursin("scf.for", ir)
    @test occursin(r"arith\.index_cast %\w+ : i32 to index", ir)

    # The first two tile elements hold the range bounds.
    input(n, m = 1) = Int32[n; m; 3:1024]
    expected(a, range) = Int32[i in range ? a[i] + 1 : 0 for i in 1:1024]
    for n in (-3, 0, 1, 2, 1000, 1024)
        a = input(n)
        b = zeros(Int32, 1024)
        run_kernel(upto_n!, Tuple{Buf, Buf}, a, b)
        @test b == expected(a, 1:n)
        b = zeros(Int32, 1024)
        run_kernel(below_n!, Tuple{Buf, Buf}, a, b)
        @test b == expected(a, 1:n)
    end
    for (m, n) in ((1, 5), (3, 3), (4, 3), (1000, 1024), (-5, -7))
        a = input(n, m)
        b = zeros(Int32, 1024)
        run_kernel(int32_m_to_n!, Tuple{Buf, Buf}, a, b)
        @test b == expected(a, m:n)
    end

    # A computed Int range may need a separate last iteration. The
    # outer loop selects the bounds for each trip of the inner one.
    ir = lower(int64_m_to_n!, Tuple{Buf, Buf})
    @test count("scf.for", ir) == 2 && occursin("arith.select", ir)
    for (m, n) in ((1, 5), (3, 3), (4, 3), (1000, 1024), (-5, -7))
        a = input(n, m)
        b = zeros(Int32, 1024)
        run_kernel(int64_m_to_n!, Tuple{Buf, Buf}, a, b)
        @test b == expected(a, m:n)
    end
    # The last element is `typemax - d`, so `d = 0` runs up to `typemax` itself.
    for d in (0, 1, 3, 4, 100)
        b = zeros(Int32, 1024)
        run_kernel(to_top!, Tuple{Buf, Buf}, input(d), b)
        @test b == Int32[1 <= i <= 4 - d for i in 1:1024]
        b = zeros(Int32, 1024)
        run_kernel(to_top32!, Tuple{Buf, Buf}, input(typemax(Int32) - Int32(d)), b)
        @test b == Int32[1 <= i <= 4 - d for i in 1:1024]
    end
end
