"""Tests for TMA store (shared -> global).

Explicit T.tma_copy(shared_buf, global_buf) emits tma_store + tma_store_arrive
(no wait). The user must explicitly call T.tma_store_wait() for
synchronization.

Plain T.copy(shared_buf, global_buf) may also auto-lower to tma_store when the
store-side TMA constraints are satisfied. In that case lowering emits both
tma_store_arrive and tma_store_wait automatically.
"""

import pytest

from tilelang import tvm as tvm
import tilelang.testing
import tilelang.language as T
import tilelang


def matmul_tma_store(
    M,
    N,
    K,
    block_M,
    block_N,
    block_K,
    in_dtype,
    out_dtype,
    accum_dtype,
    threads,
    num_stages,
):
    """GEMM with T.copy for loads and T.tma_copy for the final store (shared -> global)."""
    A_shape = (M, K)
    B_shape = (K, N)

    @T.prim_func
    def main(
        A: T.Tensor(A_shape, in_dtype),
        B: T.Tensor(B_shape, in_dtype),
        C: T.Tensor((M, N), out_dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), in_dtype)
            B_shared = T.alloc_shared((block_K, block_N), in_dtype)
            C_shared = T.alloc_shared((block_M, block_N), out_dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            T.clear(C_local)
            for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                T.copy(A[by * block_M, k * block_K], A_shared)
                T.copy(B[k * block_K, bx * block_N], B_shared)
                T.gemm(A_shared, B_shared, C_local)
            # Store: fragment -> shared, then shared -> global via T.tma_copy
            T.copy(C_local, C_shared)
            T.tma_copy(C_shared, C[by * block_M, bx * block_N])
            T.tma_store_wait()

    return main


def run_gemm_tma_store(num_stages):
    M, N, K = 1024, 1024, 1024
    block_M, block_N, block_K = 128, 128, 32
    in_dtype = T.float16
    out_dtype = T.float16
    accum_dtype = T.float32
    threads = 128

    program = matmul_tma_store(
        M,
        N,
        K,
        block_M,
        block_N,
        block_K,
        in_dtype,
        out_dtype,
        accum_dtype,
        threads,
        num_stages,
    )
    kernel = tilelang.compile(
        program,
        out_idx=[2],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
    )
    kernel_source = kernel.get_kernel_source()
    print(kernel_source)
    # exit()
    # Verify that the generated kernel contains tma_store_arrive but NOT tma_store_wait
    # (the wait is issued separately by the user via T.tma_store_wait)
    assert "tma_store_arrive" in kernel_source, "Expected tma_store_arrive in kernel source"

    profiler = kernel.get_profiler()

    def ref_program(A, B):
        import torch

        C = torch.matmul(A.to(torch.float), B.to(torch.float))
        return C.to(torch.__getattribute__(out_dtype))

    profiler.assert_allclose(ref_program, atol=1e-2, rtol=1e-2)


def auto_tma_store_copy(M, N, block_M, block_N, dtype, threads):
    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),
        C: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_N), dtype)
            T.copy(A[by * block_M, bx * block_N], A_shared)
            T.copy(A_shared, C[by * block_M, bx * block_N])

    return main


def explicit_tma_store_tiles(M, N, block_M, block_N, dtype, threads):
    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),
        C: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_N), dtype)
            T.copy(A[by * block_M, bx * block_N], A_shared)
            T.tma_copy(A_shared, C[by * block_M, bx * block_N])
            T.tma_store_wait()

    return main


def plain_tile_store(M, N, dtype):
    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),
        C: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(N // 32, M // 32, threads=128) as (bx, by):
            A_shared = T.alloc_shared((32, 32), dtype)
            T.copy(A[by * 32 : (by + 1) * 32, bx * 32 : (bx + 1) * 32], A_shared)
            T.copy(A_shared, C[by * 32 : (by + 1) * 32, bx * 32 : (bx + 1) * 32])

    return main


def shared_sub_block_store(dtype, store_op):
    @T.prim_func
    def main(
        A: T.Tensor((64, 64), dtype),
        C: T.Tensor((64, 128), dtype),
        D: T.Tensor((64, 32), dtype),
    ):
        with T.Kernel(2, threads=128) as by:
            A_shared = T.alloc_shared((32, 64), dtype)
            T.copy(A[by * 32 : (by + 1) * 32, 0:64], A_shared)
            store_op(A_shared, C[by * 32 : (by + 1) * 32, 0:64])
            T.copy(A_shared[0:32, 0:32], D[by * 32 : (by + 1) * 32, 0:32])
            T.tma_store_wait()

    return main


def rank6_tile_store(dtype):
    @T.prim_func
    def main(
        A: T.Tensor((64, 64), dtype),
        C: T.Tensor((2, 2, 2, 2, 64, 64), dtype),
    ):
        with T.Kernel(2, 2, threads=128) as (bx, by):
            A_shared = T.alloc_shared((32, 32), dtype)
            T.copy(A[by * 32 : (by + 1) * 32, bx * 32 : (bx + 1) * 32], A_shared)
            T.copy(A_shared, C[1, 1, 1, 1, by * 32 : (by + 1) * 32, bx * 32 : (bx + 1) * 32])

    return main


def full_shape_tma_store_1d(dtype, threads):
    @T.prim_func
    def main(
        C: T.Tensor((128, 128), dtype),
    ):
        with T.Kernel(threads=threads):
            C_shared = T.alloc_shared((128, 128), dtype)
            T.copy(C_shared, C)

    return main


def tma_store_wait_read_option(read):
    @T.prim_func
    def main():
        with T.Kernel(threads=128):
            T.tma_store_wait(read=read)

    return main


def run_auto_tma_store_copy():
    M = N = 256
    block_M = block_N = 128
    dtype = T.float16
    threads = 128

    program = auto_tma_store_copy(M, N, block_M, block_N, dtype, threads)
    kernel = tilelang.compile(
        program,
        out_idx=[1],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
    )
    kernel_source = kernel.get_kernel_source()
    assert "tma_store_arrive" in kernel_source, "Expected auto tma_store_arrive in kernel source"
    assert "tma_store_wait" in kernel_source, "Expected auto tma_store_wait in kernel source"
    assert "tl::tma_store_wait<0, true>();" in kernel_source, "Expected auto tma_store_wait to use default read wait"

    profiler = kernel.get_profiler()

    def ref_program(A):
        return A

    profiler.assert_allclose(ref_program, atol=1e-2, rtol=1e-2)


def run_tma_store_64bit_copy(dtype, block_N):
    import torch

    block_M = 32
    M, N = 4 * block_M, 4 * block_N
    program = explicit_tma_store_tiles(M, N, block_M, block_N, dtype, threads=128)
    kernel = tilelang.compile(program, out_idx=[1])
    assert "tma_store_arrive" in kernel.get_kernel_source(), "Expected TMA store in kernel source"

    A = torch.arange(M * N, device="cuda").reshape(M, N).to(getattr(torch, dtype))
    assert torch.equal(kernel(A), A)


def arange_tensor(M, N, dtype):
    import torch

    return (torch.arange(M * N, device="cuda") + 1).reshape(M, N).to(getattr(torch, dtype))


def run_plain_tile_store(dtype, N, offset):
    import torch

    M = 64
    if N % 32:
        program = plain_tile_store(T.dynamic("M"), T.dynamic("N"), dtype)
    else:
        program = plain_tile_store(M, N, dtype)
    kernel = tilelang.compile(program)

    A = arange_tensor(M, N, dtype)
    buffer = torch.zeros(M * N + offset, dtype=A.dtype, device="cuda")
    C = buffer[offset:].view(M, N)
    assert C.data_ptr() % 16 == 8 * offset
    kernel(A, C)

    stored = N // 32 * 32
    assert torch.equal(C[:, :stored], A[:, :stored])
    assert not C[:, stored:].any()


def run_shared_sub_block_store(dtype, store_op):
    import torch

    kernel = tilelang.compile(shared_sub_block_store(dtype, store_op))

    A = arange_tensor(64, 64, dtype)
    C = torch.zeros(64, 128, dtype=A.dtype, device="cuda")
    D = torch.zeros(64, 32, dtype=A.dtype, device="cuda")
    kernel(A, C, D)

    assert torch.equal(C[:, :64], A)
    assert not C[:, 64:].any()
    assert torch.equal(D, A[:, :32])


def run_rank6_tile_store(dtype):
    import torch

    kernel = tilelang.compile(rank6_tile_store(dtype))

    A = arange_tensor(64, 64, dtype)
    C = torch.zeros(2, 2, 2, 2, 64, 64, dtype=A.dtype, device="cuda")
    kernel(A, C)

    expected = torch.zeros_like(C)
    expected[1, 1, 1, 1] = A
    assert torch.equal(C, expected)


def run_full_shape_tma_store_1d_codegen():
    program = full_shape_tma_store_1d(T.float32, 128)
    kernel = tilelang.compile(
        program,
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
    )
    kernel_source = kernel.get_kernel_source()
    assert "tl::tma_store" in kernel_source, "Expected TMA store in kernel source"
    assert "CUtensorMap" not in kernel_source, "Expected pointer-based 1D TMA store"


def run_tma_store_wait_read_option_codegen():
    default_kernel = tilelang.compile(
        tma_store_wait_read_option(True),
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
    )
    no_read_kernel = tilelang.compile(
        tma_store_wait_read_option(False),
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
    )

    assert "tl::tma_store_wait<0, true>();" in default_kernel.get_kernel_source()
    assert "tl::tma_store_wait<0, false>();" in no_read_kernel.get_kernel_source()


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_ge(9, 0)
@pytest.mark.parametrize("dtype", ["float64", "int64"])
@pytest.mark.parametrize("block_N", [64, 6])
def test_tma_store_64bit_copy(dtype, block_N):
    run_tma_store_64bit_copy(dtype, block_N)


# TensorMap stores need a 16-byte aligned base and row stride. A plain copy does
# not promise either (odd row width, base 8 bytes off), so it must keep working.
@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_ge(9, 0)
@pytest.mark.parametrize("dtype", ["float64", "int64"])
@pytest.mark.parametrize("N, offset", [(97, 0), (64, 1)])
def test_plain_copy_64bit_store_unaligned_destination(dtype, N, offset):
    run_plain_tile_store(dtype, N, offset)


# The column sub-block of a linear tile has gaps between its rows, so its copy
# must not use 1D TMA, also when an explicit T.tma_copy made the tile linear.
@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_ge(9, 0)
@pytest.mark.parametrize("dtype", ["float64", "int64"])
@pytest.mark.parametrize("store_op", [T.copy, T.tma_copy], ids=["copy", "tma_copy"])
def test_64bit_shared_sub_block_store(dtype, store_op):
    run_shared_sub_block_store(dtype, store_op)


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_ge(9, 0)
def test_plain_copy_64bit_store_rank6_destination():
    run_rank6_tile_store("float64")


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_ge(9, 0)
def test_tma_store_2_stages():
    run_gemm_tma_store(num_stages=2)


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_ge(9, 0)
def test_tma_store_3_stages():
    run_gemm_tma_store(num_stages=3)


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_ge(9, 0)
def test_plain_copy_auto_tma_store():
    run_auto_tma_store_copy()


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_ge(9, 0)
def test_plain_copy_full_shape_tma_store_uses_1d():
    run_full_shape_tma_store_1d_codegen()


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_ge(9, 0)
def test_tma_store_wait_read_option_codegen():
    run_tma_store_wait_read_option_codegen()


if __name__ == "__main__":
    # tilelang.testing.main()
    test_tma_store_2_stages()
