import os
import platform
import re
import pytest
import torch

import triton
import triton.language as tl
from triton._C.libtriton import cpu
"""
This test is only for the CPU backend.
"""


def is_interpreter():
    return os.environ.get('TRITON_INTERPRET', '0') == '1'


def is_cpu():
    return not is_interpreter() and \
        triton.runtime.driver.active.get_current_target().backend == "cpu"


def is_x86():
    return is_cpu() and \
        triton.runtime.driver.active.get_current_target().arch == "x86_64"


def test_scalar_pointer_arith(device):

    @triton.jit
    def kernel(src, dst, BLOCK_SIZE: tl.constexpr):
        offs = tl.arange(0, BLOCK_SIZE)
        x = tl.load(src + offs)
        tl.store(dst + offs, x)

    src = torch.rand((128, ), dtype=torch.float32, device=device)
    res = torch.empty_like(src)
    meta = kernel[(1, )](src, res, BLOCK_SIZE=128)
    assert (src == res).all()

    # Check TTCIR doesn't have pointer extraction from a tensor.
    ttcir = meta.asm["ttcir"]
    assert ttcir.count("extract") == 0


@pytest.mark.parametrize("size", [32, 128, 135])
@pytest.mark.parametrize("tile_size", [16])
def test_optimize_tile_mask(size, tile_size, device):
    pytest.xfail("masked vector ops no longer eliminated by upstream canonicalizers")

    @triton.jit
    def kernel(src, dst, size, TILE_SIZE: tl.constexpr):
        for i in range(0, tl.cdiv(size, TILE_SIZE)):
            offs = tl.arange(0, TILE_SIZE) + i * TILE_SIZE
            mask = offs < size
            x = tl.load(src + offs, mask=mask, other=0)
            tl.store(dst + offs, x, mask=mask)

    src = torch.rand((size, ), dtype=torch.float32, device='cpu')
    res = torch.empty_like(src)
    meta = kernel[(1, )](src, res, size, TILE_SIZE=tile_size)
    assert (src == res).all()

    # Check number of masked loads and stores.
    tttcir = meta.asm["tttcir"]
    masked_loads = tttcir.count("maskedload")
    masked_stores = tttcir.count("maskedstore")
    if size % tile_size == 0:
        assert masked_loads == 0
        assert masked_stores == 0
    else:
        assert masked_loads == 1
        assert masked_stores == 1


# Regression test for compilation failure in masks optimization
def test_vec_cdiv(device):

    @triton.jit
    def kernel(in_ptr, out_ptr):
        offs = tl.arange(0, 16)
        x = tl.load(in_ptr + offs)
        res = (x + 15) // 16
        tl.store(out_ptr + offs, res)

    arg0 = torch.zeros((16, ), dtype=torch.int32)
    arg1 = torch.empty_like(arg0)
    kernel[(1, )](arg0, arg1)


@pytest.mark.cpu
def test_cpu_triple_matches_compiled_target(device):
    if device != "cpu":
        pytest.skip("CPU target triple test requires --device cpu.")

    @triton.jit
    def kernel(dst):
        tl.store(dst, 1)

    output = torch.empty((), dtype=torch.int32, device=device)
    compiled = kernel[(1, )](output)
    assert output.item() == 1

    triple = cpu.llvm.get_cpu_triple()
    target = re.search(r'target triple = "([^"]+)"', compiled.asm["llir"])
    assert target is not None
    assert target.group(1) == triple
    machine = platform.machine().lower()
    # On macOS, both Python and LLVM can report arm64. Apply aliases to both
    # values to avoid comparing aarch64 with arm64 and failing incorrectly.
    arch_aliases = {"arm64": "aarch64", "amd64": "x86_64"}
    expected_arch = arch_aliases.get(machine, machine)
    reported_arch = triple.split("-")[0]
    assert arch_aliases.get(reported_arch, reported_arch) == expected_arch


@pytest.mark.cpu
def test_x86_codegen_respects_missing_avx512(device):
    if device != "cpu" or not is_x86():
        pytest.skip("x86 codegen test requires --device cpu on x86_64.")
    if cpu.llvm.get_cpu_features().get("avx512f", False):
        pytest.skip("The host supports AVX-512.")

    @triton.jit
    def kernel(src, dst, BLOCK: tl.constexpr):
        offsets = tl.arange(0, BLOCK)
        tl.store(dst + offsets, tl.load(src + offsets) * 2)

    src = torch.arange(1024, dtype=torch.float32, device=device)
    dst = torch.empty_like(src)
    compiled = kernel.warmup(src, dst, BLOCK=1024, grid=(1, ))
    assert "zmm" not in compiled.asm["asm"]


@pytest.mark.skipif(not is_x86(), reason="Only x86 uses scalar loops without AVX-512")
@pytest.mark.parametrize("avx512", [False, True])
def test_indexed_access_without_avx512(avx512, device, monkeypatch, tmp_path):

    @triton.jit
    def kernel(src, dst, idx, n, BLOCK_SIZE: tl.constexpr):
        offs = tl.arange(0, BLOCK_SIZE)
        mask = offs < n
        i = tl.load(idx + offs, mask=mask, other=0)
        tl.store(dst + i, tl.load(src + i, mask=mask, other=0), mask=mask)

    features = {**cpu.llvm.get_cpu_features(), "avx512f": avx512}
    monkeypatch.setattr(cpu.llvm, "get_cpu_features", lambda: features)
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    src = torch.rand((50, ), dtype=torch.float32, device=device)
    idx = torch.randperm(50, dtype=torch.int32, device=device)
    res = torch.zeros_like(src)
    meta = kernel[(1, )](src, res, idx, 50, BLOCK_SIZE=64)
    assert (src == res).all()

    ttcir = meta.asm["ttcir"]
    assert ("vector.gather" in ttcir) == avx512
    assert ("vector.scatter" in ttcir) == avx512
