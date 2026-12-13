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

@testset "runtime while bounds" begin
    for n in (-1, 0, 1, 5, 1024)
        a = Int32[n; 2:1024]
        b = zero(a)
        run_kernel(while_upto!, Tuple{Buf, Buf}, a, b)
        @test b == Int32[i <= n for i in 1:1024]
        fill!(b, 0)
        run_kernel(while_sum!, Tuple{Buf, Buf}, a, b)
        @test b == Int32[sum(a[1:n]); zeros(Int32, 1023)]
    end
end
