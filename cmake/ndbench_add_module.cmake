# Compile a Python module that can use the C++ core.
#
#   ndbench_add_module(<target> <source>...)
#
# The module must have the name of the target, or the one given with the property OUTPUT_NAME.
# Installing it is up to the caller.
function(ndbench_add_module target)
    nanobind_add_module(${target} NB_STATIC NB_DOMAIN ${NDBENCH_DOMAIN} ${ARGN})
    target_link_libraries(${target} PRIVATE ndbench::core)
    # Without contractions (fused multiply-add), the rounding does not depend on the processor
    target_compile_options(${target} PRIVATE -Wall -Wextra -ffp-contract=off)
endfunction()
