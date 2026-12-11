import inspect
from functools import wraps

import triton.language as tl
from triton._C.libtriton import cpu as _cpu
from triton.language import core
from triton.language.core import builtin
from triton import jit


def _check_args(dtypes):
    """
    Convert arguments to tensors and check their dtypes, like extern_elementwise
    does for the libdevice functions that call into a library.
    """

    def wrapper(fn):
        signature = inspect.signature(fn)

        @wraps(fn)
        def check(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            _semantic = bound.arguments["_semantic"]
            for name, arg in bound.arguments.items():
                if name.startswith("_"):
                    continue
                arg = _semantic.to_tensor(arg)
                if arg.type.scalar.name not in dtypes:
                    raise ValueError(f"Expected dtype {dtypes} but got {arg.type.scalar.name}")
                bound.arguments[name] = arg
            return fn(*bound.args, **bound.kwargs)

        return check

    return wrapper


_float_dtypes = ["fp32", "fp64"]
_int_dtypes = ["int32", "int64"]


@core.extern
@_check_args(_float_dtypes)
def acos(arg0, _semantic=None):
    return core.tensor(_cpu.ir.create_acos(_semantic.builder, arg0.handle), arg0.type)


@core.extern
@_check_args(_float_dtypes)
def acosh(arg0, _semantic=None):
    return core.tensor(_cpu.ir.create_acosh(_semantic.builder, arg0.handle), arg0.type)


@core.extern
@_check_args(_float_dtypes)
def asin(arg0, _semantic=None):
    return core.tensor(_cpu.ir.create_asin(_semantic.builder, arg0.handle), arg0.type)


@core.extern
@_check_args(_float_dtypes)
def asinh(arg0, _semantic=None):
    return core.tensor(_cpu.ir.create_asinh(_semantic.builder, arg0.handle), arg0.type)


@core.extern
@_check_args(_float_dtypes)
def atan(arg0, _semantic=None):
    return core.tensor(_cpu.ir.create_atan(_semantic.builder, arg0.handle), arg0.type)


@core.extern
@_check_args(_float_dtypes)
def atanh(arg0, _semantic=None):
    return core.tensor(_cpu.ir.create_atanh(_semantic.builder, arg0.handle), arg0.type)


@core.extern
@_check_args(_float_dtypes)
def cbrt(arg0, _semantic=None):
    return core.tensor(_cpu.ir.create_cbrt(_semantic.builder, arg0.handle), arg0.type)


@core.extern
@_check_args(_float_dtypes)
def cos(arg0, _semantic=None):
    return core.tensor(_semantic.builder.create_cos(arg0.handle), arg0.type)


@core.extern
@_check_args(_float_dtypes)
def cosh(arg0, _semantic=None):
    return core.tensor(_cpu.ir.create_cosh(_semantic.builder, arg0.handle), arg0.type)


@core.extern
@_check_args(_float_dtypes)
def erf(arg0, _semantic=None):
    return core.tensor(_semantic.builder.create_erf(arg0.handle), arg0.type)


@core.extern
@_check_args(_float_dtypes)
def exp(arg0, _semantic=None):
    return core.tensor(_semantic.builder.create_exp(arg0.handle), arg0.type)


@core.extern
@_check_args(_float_dtypes)
def exp2(arg0, _semantic=None):
    return core.tensor(_semantic.builder.create_exp2(arg0.handle), arg0.type)


@core.extern
@_check_args(_float_dtypes)
def expm1(arg0, _semantic=None):
    return core.tensor(_cpu.ir.create_expm1(_semantic.builder, arg0.handle), arg0.type)


@core.extern
@_check_args(_float_dtypes)
def floor(arg0, _semantic=None):
    return core.tensor(_semantic.builder.create_floor(arg0.handle), arg0.type)


@core.extern
@_check_args(_float_dtypes)
def log(arg0, _semantic=None):
    return core.tensor(_semantic.builder.create_log(arg0.handle), arg0.type)


@core.extern
@_check_args(_float_dtypes)
def log2(arg0, _semantic=None):
    return core.tensor(_semantic.builder.create_log2(arg0.handle), arg0.type)


@core.extern
@_check_args(_float_dtypes)
def log10(arg0, _semantic=None):
    return core.tensor(_cpu.ir.create_log10(_semantic.builder, arg0.handle), arg0.type)


@core.extern
@_check_args(_float_dtypes)
def log1p(arg0, _semantic=None):
    return core.tensor(_cpu.ir.create_log1p(_semantic.builder, arg0.handle), arg0.type)


@core.extern
@_check_args(_float_dtypes)
def sin(arg0, _semantic=None):
    return core.tensor(_semantic.builder.create_sin(arg0.handle), arg0.type)


@core.extern
@_check_args(_float_dtypes)
def rsqrt(arg0, _semantic=None):
    return core.tensor(_semantic.builder.create_rsqrt(arg0.handle), arg0.type)


@core.extern
@_check_args(_float_dtypes)
def sqrt(arg0, _semantic=None):
    return core.tensor(_semantic.builder.create_sqrt(arg0.handle), arg0.type)


@core.extern
@_check_args(_float_dtypes)
def sinh(arg0, _semantic=None):
    return core.tensor(_cpu.ir.create_sinh(_semantic.builder, arg0.handle), arg0.type)


@core.extern
@_check_args(_float_dtypes)
def tan(arg0, _semantic=None):
    return core.tensor(_cpu.ir.create_tan(_semantic.builder, arg0.handle), arg0.type)


@core.extern
@_check_args(_float_dtypes)
def tanh(arg0, _semantic=None):
    return core.tensor(_cpu.ir.create_tanh(_semantic.builder, arg0.handle), arg0.type)


@core.extern
@_check_args(_float_dtypes)
def trunc(arg0, _semantic=None):
    return core.tensor(_cpu.ir.create_trunc(_semantic.builder, arg0.handle), arg0.type)


@core.extern
def ceil(arg0, _semantic=None):
    return core.extern_elementwise(
        "", "", [arg0], {
            (core.dtype("fp32"), ): ("Sleef_ceilf%(numel)", core.dtype("fp32")),
            (core.dtype("fp64"), ): ("Sleef_ceild%(numel)", core.dtype("fp64")),
        }, is_pure=True, _semantic=_semantic)


@core.extern
def pow(arg0, arg1, _semantic=None):
    return core.extern_elementwise(
        "", "", [arg0, arg1], {
            (core.dtype("fp32"), core.dtype("fp32")): ("Sleef_powf%(numel)_u10", core.dtype("fp32")),
            (core.dtype("fp64"), core.dtype("fp64")): ("Sleef_powd%(numel)_u10", core.dtype("fp64")),
        }, is_pure=True, _semantic=_semantic)


@core.extern
def fmod(arg0, arg1, _semantic=None):
    return core.extern_elementwise(
        "", "", [arg0, arg1], {
            (core.dtype("fp32"), core.dtype("fp32")): ("Sleef_fmodf%(numel)", core.dtype("fp32")),
            (core.dtype("fp64"), core.dtype("fp64")): ("Sleef_fmodd%(numel)", core.dtype("fp64")),
        }, is_pure=True, _semantic=_semantic)


@core.extern
@_check_args(_float_dtypes)
def rint(arg0, _semantic=None):
    return core.tensor(_cpu.ir.create_roundeven(_semantic.builder, arg0.handle), arg0.type)


@core.extern
@_check_args(_float_dtypes)
def nearbyint(arg0, _semantic=None):
    # Triton kernels always run in the default round-to-nearest-even mode.
    return core.tensor(_cpu.ir.create_roundeven(_semantic.builder, arg0.handle), arg0.type)


@core.extern
@_check_args(_float_dtypes)
def round(arg0, _semantic=None):
    return core.tensor(_cpu.ir.create_round(_semantic.builder, arg0.handle), arg0.type)


@core.extern
@_check_args(_float_dtypes)
def copysign(arg0, arg1, _semantic=None):
    arg0, arg1 = core.binary_op_type_legalization(arg0, arg1, _semantic)
    return core.tensor(_cpu.ir.create_copysign(_semantic.builder, arg0.handle, arg1.handle), arg0.type)


# Bit-counting functions return int32 for both 32-bit and 64-bit inputs, like
# CUDA's __nv_popc/__nv_popcll and friends.
@core.extern
@_check_args(_int_dtypes)
def popc(arg0, _semantic=None):
    res = core.tensor(_cpu.ir.create_ctpop(_semantic.builder, arg0.handle), arg0.type)
    return _semantic.cast(res, tl.int32)


@core.extern
@_check_args(_int_dtypes)
def clz(arg0, _semantic=None):
    res = core.tensor(_cpu.ir.create_ctlz(_semantic.builder, arg0.handle), arg0.type)
    return _semantic.cast(res, tl.int32)


@core.extern
def _cttz(arg0, _semantic=None):
    return core.tensor(_cpu.ir.create_cttz(_semantic.builder, arg0.handle), arg0.type)


@jit
def _ffs(arg0):
    # Position of the least significant set bit, counting from 1; 0 if no bit is set.
    return tl.where(arg0 == 0, 0, _cttz(arg0) + 1).to(tl.int32)


@builtin
@_check_args(_int_dtypes)
def ffs(arg0, _semantic=None, _generator=None):
    return _generator.call_JitFunction(_ffs, (arg0, ), kwargs={})


@jit
def _const(v, dtype):
    """
    Create a scalar with value :v of type :dtype.
    """
    return tl.full((), v, dtype)


@jit
def _is_special_float(arg0, uint_dtype, kind: tl.constexpr):
    # By default, Triton assumes constexprs are int32. Thus, when we do operations with constants,
    # we end up auto-promoting smaller integer types to int32, which is undesirable. Thus we
    # explicitly cast them to our desired type here.
    one = _const(1, uint_dtype)
    zero = _const(0, uint_dtype)

    bitwidth: tl.constexpr = arg0.dtype.primitive_bitwidth
    exponent_width: tl.constexpr = bitwidth - 1 - arg0.dtype.fp_mantissa_width
    mantissa_width: tl.constexpr = arg0.dtype.fp_mantissa_width

    uintval = arg0.to(uint_dtype, bitcast=True)
    exponent = uintval << one >> _const(mantissa_width, uint_dtype) + one
    exp_is_all_ones = exponent == (one << _const(exponent_width, uint_dtype)) - one
    shifted_mantissa = uintval << _const(exponent_width, uint_dtype) + one

    if kind == "nan":
        return exp_is_all_ones & (shifted_mantissa != zero)
    elif kind == "inf":
        return exp_is_all_ones & (shifted_mantissa == zero)
    elif kind == "finite":
        return ~exp_is_all_ones
    else:
        raise ValueError(f"Unexpected kind {kind}")


@builtin
def isnan(arg0, _semantic=None, _generator=None):
    if not arg0.dtype.is_floating():
        raise ValueError("isnan expects a floating point type")
    bitwidth = arg0.dtype.primitive_bitwidth
    uint_dtype = tl.core.get_int_dtype(bitwidth, signed=False)
    return _generator.call_JitFunction(_is_special_float, (arg0, uint_dtype, "nan"), kwargs={})


@builtin
def isinf(arg0, _semantic=None, _generator=None):
    if not arg0.dtype.is_floating():
        raise ValueError("isinf expects a floating point type")
    bitwidth = arg0.dtype.primitive_bitwidth
    uint_dtype = tl.core.get_int_dtype(bitwidth, signed=False)
    return _generator.call_JitFunction(_is_special_float, (arg0, uint_dtype, "inf"), kwargs={})


@builtin
def finitef(arg0, _semantic=None, _generator=None):
    if not arg0.dtype.is_floating():
        raise ValueError("finitef expects a floating point type")
    bitwidth = arg0.dtype.primitive_bitwidth
    uint_dtype = tl.core.get_int_dtype(bitwidth, signed=False)
    return _generator.call_JitFunction(_is_special_float, (arg0, uint_dtype, "finite"), kwargs={})


@builtin
def isfinited(arg0, _semantic=None, _generator=None):
    if not arg0.dtype.is_floating():
        raise ValueError("isfinited expects a floating point type")
    bitwidth = arg0.dtype.primitive_bitwidth
    uint_dtype = tl.core.get_int_dtype(bitwidth, signed=False)
    return _generator.call_JitFunction(_is_special_float, (arg0, uint_dtype, "finite"), kwargs={})


@jit
def _signbit(arg0, uint_dtype: tl.constexpr):
    bitwidth: tl.constexpr = arg0.dtype.primitive_bitwidth
    return arg0.to(uint_dtype, bitcast=True) >> (bitwidth - 1)


@builtin
def signbit(arg0, _semantic=None, _generator=None):
    if not arg0.dtype.is_floating():
        raise ValueError("signbit expects a floating point type")
    bitwidth = arg0.dtype.primitive_bitwidth
    uint_dtype = tl.core.get_int_dtype(bitwidth, signed=False)
    return _generator.call_JitFunction(_signbit, (arg0, uint_dtype), kwargs={})
