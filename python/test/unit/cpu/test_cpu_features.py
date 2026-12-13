import platform
import subprocess

import pytest

pytestmark = pytest.mark.cpu


def test_cpu_features(device):
    """The backend and LLVM codegen should use the same Arm feature query."""
    if device != "cpu":
        pytest.skip("CPU capability tests require --device cpu.")

    from triton._C.libtriton import cpu
    from triton.backends.compiler import GPUTarget
    from triton.backends.cpu.compiler import CPUBackend

    features = cpu.llvm.get_cpu_features()
    enabled = sorted(feature for feature, on in features.items() if on)
    print(f"CPU features: {enabled}")
    print(f"Arm FEAT_BF16 supported: {features.get('bf16', False)}")
    assert isinstance(features, dict)
    assert all(isinstance(feature, str) and isinstance(on, bool) for feature, on in features.items())

    arch = cpu.llvm.get_cpu_triple().split("-")[0]
    if arch in ("aarch64", "arm64"):
        backend = CPUBackend(GPUTarget("cpu", arch, 0))
        assert backend.cpu_features == features
        if platform.system() == "Darwin":
            native = subprocess.run(["sysctl", "-n", "hw.optional.arm.FEAT_BF16"], capture_output=True, text=True)
            if native.returncode == 0 and native.stdout.strip() == "1":
                assert features.get("bf16", False)


def test_cpu_cache_key_llvm_target(monkeypatch):
    import triton
    import triton.language as tl
    from triton._C.libtriton import cpu
    from triton.backends.compiler import GPUTarget
    from triton.backends.cpu.compiler import CPUBackend, CPUOptions
    from triton.compiler import ASTSource
    from triton.runtime.cache import get_cache_key

    @triton.jit
    def kernel(dst):
        tl.store(dst, 1)

    target = GPUTarget("cpu", "x86_64", 0)
    src = ASTSource(kernel, signature={"dst": "*i32"})
    options = CPUOptions()

    def cache_key(features, name="znver4", triple="x86_64-unknown-linux-gnu"):
        monkeypatch.setattr(cpu.llvm, "get_cpu_triple", lambda: triple)
        monkeypatch.setattr(cpu.llvm, "get_cpu_name", lambda: name)
        monkeypatch.setattr(cpu.llvm, "get_cpu_features", lambda: features.copy())
        return get_cache_key(src, CPUBackend(target), options, env_vars={})

    enabled = {"avx2": True, "avx512f": True}
    disabled = {"avx2": True, "avx512f": False}
    enabled_key = cache_key(enabled)
    disabled_key = cache_key(disabled)
    assert enabled_key == cache_key({"avx512f": True, "avx2": True})
    assert enabled_key != disabled_key
    # An omitted feature can inherit the CPU model's default in LLVM.
    assert disabled_key != cache_key({"avx2": True})
    assert enabled_key != cache_key(enabled, name="znver5")
    assert enabled_key != cache_key(enabled, triple="x86_64-unknown-linux-musl")

    amx_features = {"amx-tile": True, "amx-int8": True}
    monkeypatch.setattr(cpu, "enable_amx", lambda: True)
    amx_enabled_key = cache_key(amx_features, name="sapphirerapids")
    monkeypatch.setattr(cpu, "enable_amx", lambda: False)
    with pytest.warns(UserWarning, match="Couldn't enable AMX"):
        amx_denied_key = cache_key(amx_features, name="sapphirerapids")
    assert amx_enabled_key != amx_denied_key
    assert amx_denied_key != cache_key({"amx-tile": False, "amx-int8": False}, name="sapphirerapids")
