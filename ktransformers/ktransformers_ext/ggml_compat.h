#pragma once

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "ggml-common.h"
#include "ggml-quants.h"
#include "ggml-cpu-quants.h"

#ifndef GGML_TASK_TYPE_INIT
#define GGML_TASK_TYPE_INIT 0
#endif

#ifndef GGML_TASK_TYPE_COMPUTE
#define GGML_TASK_TYPE_COMPUTE 1
#endif

#ifndef GGML_TASK_TYPE_FINALIZE
#define GGML_TASK_TYPE_FINALIZE 2
#endif

struct ggml_internal_type_traits_compat {
    ggml_to_float_t to_float;
    ggml_from_float_t from_float;
    ggml_type vec_dot_type;
};

inline ggml_internal_type_traits_compat ggml_internal_get_type_traits(ggml_type type) {
    const ggml_type_traits * base = ggml_get_type_traits(type);
    const ggml_type_traits_cpu * cpu = ggml_get_type_traits_cpu(type);
    return {
        base ? base->to_float : nullptr,
        cpu ? cpu->from_float : nullptr,
        cpu ? cpu->vec_dot_type : type,
    };
}
