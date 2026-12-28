# Tests for the tools that build a design and for what a build leaves on disk:
# aiecc, the compiler of the cores, the build directories and the cache of
# builds. None of them needs an NPU.

@isdefined(IRON_TEST_SETUP) || include("setup.jl")

@testset "aiecc leaves no earlier outputs" begin
    # Outputs of an earlier compile in the same directory must not pass for this
    # one's when aiecc writes none.
    mktempdir() do dir
        mlir = joinpath(dir, "bad.mlir")
        write(mlir, "this is not MLIR")
        xclbin, insts = joinpath(dir, "design.xclbin"), joinpath(dir, "insts.bin")
        write(xclbin, "stale")
        write(insts, "stale")
        # The exception holds the command, environment included; it is not shown.
        failed = try
            redirect_stdio(; stdout = devnull, stderr = devnull) do
                IRON.aiecc_compile(mlir; workdir = dir, xclbin, insts)
            end
            false
        catch
            true
        end
        @test failed
        @test !isfile(xclbin)
        @test !isfile(insts)
    end
end

@testset "builds of the toolchain that are needed" begin
    jll, peano = IRON.mlir_aie_jll, IRON.AIE_LLVM_Toolchain_jll
    @test IRON.check_toolchain(peano.artifact_dir) === nothing
    for package in (jll, peano)
        newer = (package => v"99.0.0+1",)
        message = "$(nameof(package)) $(pkgversion(package)) is loaded and 99.0.0+1 is needed"
        @test_throws message IRON.check_toolchain(peano.artifact_dir; builds = newer)
    end
    # The number of the build counts, and a Peano of the user's own has none.
    exact = pkgversion(jll)
    after = VersionNumber(exact.major, exact.minor, exact.patch, (), (exact.build[1] + 1,))
    @test IRON.check_toolchain(peano.artifact_dir; builds = (jll => exact,)) === nothing
    @test_throws "is needed" IRON.check_toolchain(peano.artifact_dir; builds = (jll => after,))
    @test IRON.check_toolchain("/opt/llvm-aie"; builds = (peano => v"99",)) === nothing
    @test_throws "is needed" IRON.check_toolchain("/opt/llvm-aie"; builds = (jll => v"99",))
end

@testset "external tools" begin
    mktempdir() do dir
        log = joinpath(dir, "tool.log")
        # A failure reports the command line and the output, and nothing of
        # the environment the command carries.
        failing = addenv(`sh -c 'echo first; echo oops >&2; exit 3'`, "IRON_TEST_SECRET" => "hunter2")
        failure = try
            IRON.run_tool(failing, log)
            nothing
        catch err
            err
        end
        # Of which the log is known.
        @test failure isa IRON.ToolFailure && failure.log == abspath(log)
        message = sprint(showerror, failure)
        @test occursin("sh -c", message) && occursin("exit status 3", message)
        @test occursin("first\noops", message) && occursin(log, message)
        @test !occursin("hunter2", message) && !occursin("IRON_TEST_SECRET", message)
        @test !occursin("setenv", message)
        @test read(log, String) == "first\noops\n"
        # Only the end of a long output is shown.
        noisy = `sh -c 'seq 1 100; exit 1'`
        message = try
            IRON.run_tool(noisy, log)
            ""
        catch err
            sprint(showerror, err)
        end
        @test occursin("last 40 lines", message)
        @test occursin("\n61\n", message) && !occursin("\n60\n", message)
        @test IRON.run_tool(`true`, log) === nothing
        # What a tool that succeeds prints is for those who ask for it.
        chatty = `sh -c 'echo wrote; echo warning >&2'`
        shown(; kwargs...) = mktemp() do _, io
            redirect_stderr(() -> IRON.run_tool(chatty, log; kwargs...), io)
            flush(io)
            read(seekstart(io), String)
        end
        @test shown() == ""
        @test read(log, String) == "wrote\nwarning\n"
        @test shown(; show = true) == "wrote\nwarning\n"
        @test_logs (:debug, r"`sh` succeeded") min_level = Base.CoreLogging.Debug IRON.run_tool(chatty, log)
        # A program that cannot be started is named with its arguments, and
        # neither the error nor what is shown as its cause has the
        # environment. The command carries a dummy environment only.
        unstartable(program) = setenv(`$program --flag`, "IRON_TEST_SECRET" => "hunter2")
        noexec = joinpath(dir, "noexec")
        touch(noexec)
        for (program, why) in ((joinpath(dir, "missing"), "no such file"), (noexec, "permission denied"))
            stack = try
                IRON.run_tool(unstartable(program), log)
                []
            catch
                current_exceptions()
            end
            @test length(stack) == 1
            message = sprint(showerror, only(stack).exception)
            @test occursin("could not start `$program --flag`", message) && occursin(why, message)
            @test !occursin("hunter2", message) && !occursin("IRON_TEST_SECRET", message)
        end
    end
end

@testset "temporary build directories" begin
    # One that was used is removed, unless an error may name a log in it.
    used = IRON.in_workdir() do dir
        write(joinpath(dir, "aiecc.log"), "built")
        dir
    end
    @test !ispath(used)
    kept = Ref("")
    @test_throws "its output is in" IRON.in_workdir() do dir
        kept[] = dir
        throw(IRON.ToolFailure(joinpath(dir, "aiecc.log"), "the tool failed; its output is in $(joinpath(dir, "aiecc.log"))"))
    end
    @test isdir(kept[])
    rm(kept[]; recursive = true)
    # An error that names the directory for another reason has no use for it.
    @test_throws "nothing in" IRON.in_workdir() do dir
        kept[] = dir
        error("nothing in $dir")
    end
    @test !ispath(kept[])
    # An error that says all there is to say has no use for the directory.
    @test_throws DimensionMismatch IRON.in_workdir() do dir
        kept[] = dir
        throw(DimensionMismatch("4 words for 5"))
    end
    @test !ispath(kept[])
end

@testset "a build that is stored outlasts entries that were never read" begin
    # In a process of its own, since the cache reads its folder and its
    # budget once: a small budget, an entry that is only stored, a build,
    # and then writes that go over the budget.
    mktempdir() do dir
        script = """
        using IRON
        using IRON: ObjCache
        filler(i) = fill(UInt8(i), 256 * 1024)
        ObjCache.put!("IRON/test", ObjCache.keyhash(1, "stored"), filler(0))
        IRON.cached_build(() -> filler(1), "IRON/test", "built"; schema = 1)
        for i in 2:40
            ObjCache.put!("IRON/test", ObjCache.keyhash(1, "filler", i), filler(i))
        end
        held(fields...) = ObjCache.get("IRON/test", ObjCache.keyhash(1, fields...)) !== nothing
        print(ObjCache.enabled(), " ", ObjCache.HAS_KV_API, " ", held("stored"), " ", held("built"), " ", held("filler", 40))
        """
        command = addenv(
            `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $script`,
            "JULIA_OBJCACHE_PATH" => dir, "JULIA_OBJCACHE_CAPACITY" => string(4 * 1024 * 1024),
        )
        errors = IOBuffer()
        printed = read(pipeline(command; stderr = errors), String)
        said = String(take!(errors))
        if startswith(printed, "false")
            # No store in this environment (`JULIA_OBJCACHE=0`, or a
            # folder that cannot hold one): nothing to test.
            @test_skip printed == "true false false true true"
        elseif startswith(printed, "true true")
            # Julia's own store queues its writes, so the read after a
            # build may miss (see `cached_build`).
            @test_skip printed == "true false false true true"
        else
            printed == "true false false true true" || println(stderr, said)
            @test printed == "true false false true true"
        end
    end
end
