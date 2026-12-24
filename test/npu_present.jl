# Whether an NPU is there to run on: the accelerator device of the driver, unless
# `IRON_TEST_NPU=0` asks to leave it alone. `IRON_TEST_NPU=build` runs the
# tests without one, to build their designs (see `npu_build.jl`).
npu_present() = get(ENV, "IRON_TEST_NPU", "1") == "build" || (
    get(ENV, "IRON_TEST_NPU", "1") != "0" && isdir("/dev/accel") &&
        any(startswith("accel"), readdir("/dev/accel"))
)
