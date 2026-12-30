# The comparisons of the examples with the host. `IRON_CHECK=0` leaves them out,
# for example to build the designs on a machine without an NPU.

const CHECK = get(ENV, "IRON_CHECK", "1") == "1"

# Stop with `message` unless `ok`.
check(ok, message) = (ok || !CHECK) ? nothing : error(message)
