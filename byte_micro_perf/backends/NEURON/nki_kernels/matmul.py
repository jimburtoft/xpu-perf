"""NKI GEMM kernels for xpu-perf Neuron backend.

Implements tiled matrix multiplication C = A @ B using NKI Beta 2 APIs,
targeting NeuronCore-v3 (trn2). Designed to handle all shapes from the
xpu-perf GEMM workload:
  - M: 1 to 32768 (including non-tile-aligned values like 1, 2, 4, 8, 16, 32, 64)
  - K: 1024, 4096, 8192 (always multiples of 128)
  - N: 1024, 4096, 8192 (always multiples of 512)

Layout mapping to nc_matmul:
  nc_matmul computes: dst = stationary.T @ moving
  For C = A @ B:
    stationary = A^T  shape [K_tile, M_tile]  (partition=K, free=M)
    moving     = B    shape [K_tile, N_tile]  (partition=K, free=N)
    dst        = C    shape [M_tile, N_tile]  (partition=M, free=N)

  Input A [M, K] must be transposed to [K, M] before loading as stationary.
  We accept A^T [K, M] as a kernel argument (transposed on the host side).

Kernels:
  nki_matmul_kernel                  -- BF16/FP16/FP32 GEMM (original)
  nki_matmul_fp8_kernel              -- FP8 GEMM with double_row (2x throughput)
  nki_matmul_fp8_no_double_row_kernel -- FP8 GEMM without double_row (control)

double_row layout:
  The double_row perf mode requires 3D tensors [partition, 2, free].
  The hardware processes 2 rows in parallel per cycle, doubling throughput.
  The "2" dimension acts as additional contraction -- both rows contribute
  to the same PSUM output. For standalone GEMM, we pack consecutive K
  half-tiles into the "2" dimension:
    stationary: [K_HALF, 2, m_size]  -- K_HALF rows from even K, K_HALF from odd K
    moving:     [K_HALF, 2, n_size]  -- same K split
  This processes 2*K_HALF = TILE_K elements of K per instruction, same as
  the regular kernel, but at 2x throughput.

NOTE: The kernel returns the output via nl.hbm allocation. Writing to an
input parameter is not visible to XLA (operand_output_aliases is empty).
"""

import nki
import nki.language as nl
import nki.isa as nisa
from nki.isa import matmul_perf_mode


# Hardware tile limits for NeuronCore-v3
TILE_K = 128  # nl.tile_size.pmax -- partition/contraction dimension
TILE_M = 128  # nl.tile_size.gemm_stationary_fmax -- stationary free dim
TILE_N = 512  # nl.tile_size.gemm_moving_fmax -- moving free dim

# For double_row: half the K tile, pack 2 halves into dim-1
K_HALF = TILE_K // 2  # 64


@nki.jit
def nki_matmul_kernel(a_t_hbm, b_hbm):
    """Tiled GEMM: C[M,N] = A[M,K] @ B[K,N].

    Args:
        a_t_hbm: A transposed, shape [K, M], in HBM.
        b_hbm:   B, shape [K, N], in HBM.

    Returns:
        c_hbm: C (output), shape [M, N], allocated in HBM.
    """
    K = a_t_hbm.shape[0]
    M = a_t_hbm.shape[1]
    N = b_hbm.shape[1]

    # Allocate output in HBM -- this is returned to the XLA runtime
    c_hbm = nl.ndarray((M, N), dtype=a_t_hbm.dtype, buffer=nl.hbm)

    # Number of tiles along each dimension
    num_k_tiles = K // TILE_K
    num_m_tiles = (M + TILE_M - 1) // TILE_M
    num_n_tiles = (N + TILE_N - 1) // TILE_N

    # Outer loop over M tiles
    for m_tile_idx in nl.affine_range(num_m_tiles):
        m_start = m_tile_idx * TILE_M
        m_size = min(M - m_start, TILE_M)

        # Inner loop over N tiles
        for n_tile_idx in nl.affine_range(num_n_tiles):
            n_start = n_tile_idx * TILE_N
            n_size = min(N - n_start, TILE_N)

            # Allocate PSUM for accumulation across K tiles.
            # nc_matmul accumulates into PSUM -- fresh allocation starts at 0.
            result_psum = nl.ndarray((m_size, n_size), dtype=nl.float32, buffer=nl.psum)

            # K-dimension blocking with sequential_range to preserve
            # accumulation order in PSUM
            for k_idx in nl.sequential_range(num_k_tiles):
                # Load A^T tile: [TILE_K, m_size]
                a_tile = nl.ndarray(
                    (TILE_K, m_size), dtype=a_t_hbm.dtype, buffer=nl.sbuf
                )
                nisa.dma_copy(
                    dst=a_tile,
                    src=a_t_hbm[
                        k_idx * TILE_K : (k_idx + 1) * TILE_K,
                        m_start : m_start + m_size,
                    ],
                )

                # Load B tile: [TILE_K, n_size]
                b_tile = nl.ndarray((TILE_K, n_size), dtype=b_hbm.dtype, buffer=nl.sbuf)
                nisa.dma_copy(
                    dst=b_tile,
                    src=b_hbm[
                        k_idx * TILE_K : (k_idx + 1) * TILE_K,
                        n_start : n_start + n_size,
                    ],
                )

                # nc_matmul: result_psum += a_tile.T @ b_tile
                nisa.nc_matmul(
                    dst=result_psum,
                    stationary=a_tile,
                    moving=b_tile,
                )

            # Move PSUM -> SBUF -> HBM
            result_sbuf = nl.ndarray(
                (m_size, n_size), dtype=a_t_hbm.dtype, buffer=nl.sbuf
            )
            nisa.tensor_copy(dst=result_sbuf, src=result_psum)
            nisa.dma_copy(
                dst=c_hbm[m_start : m_start + m_size, n_start : n_start + n_size],
                src=result_sbuf,
            )

    return c_hbm


@nki.jit
def nki_matmul_fp8_kernel(a_t_hbm, b_hbm):
    """FP8 Tiled GEMM with double_row: C[M,N] = A[M,K] @ B[K,N].

    Uses FP8 inputs with double_row performance mode for 2x matmul
    throughput on NeuronCore-v3 (trn2).

    double_row requires 3D tensors [partition, 2, free]. We pack
    consecutive K half-tiles into the "2" dimension:
      stationary: [K_HALF, 2, m_size]  -- two K halves interleaved
      moving:     [K_HALF, 2, n_size]  -- same
    The hardware processes both rows simultaneously, doubling throughput.
    The "2" dimension is contracted (accumulated) into the same PSUM.

    Pattern derived from nki-library output_projection_cte_quantization.py
    (lines 338-353) and output_projection_tkg.py (lines 686-693).

    Args:
        a_t_hbm: A transposed, shape [K, M], in HBM. dtype: FP8.
        b_hbm:   B, shape [K, N], in HBM. dtype: FP8.

    Returns:
        c_hbm: C (output), shape [M, N], dtype BF16, allocated in HBM.
    """
    K = a_t_hbm.shape[0]
    M = a_t_hbm.shape[1]
    N = b_hbm.shape[1]

    c_hbm = nl.ndarray((M, N), dtype=nl.bfloat16, buffer=nl.hbm)

    # Each K tile is split into 2 halves for double_row
    num_k_tiles = K // TILE_K
    num_m_tiles = (M + TILE_M - 1) // TILE_M
    num_n_tiles = (N + TILE_N - 1) // TILE_N

    for m_tile_idx in nl.affine_range(num_m_tiles):
        m_start = m_tile_idx * TILE_M
        m_size = min(M - m_start, TILE_M)

        for n_tile_idx in nl.affine_range(num_n_tiles):
            n_start = n_tile_idx * TILE_N
            n_size = min(N - n_start, TILE_N)

            result_psum = nl.ndarray((m_size, n_size), dtype=nl.float32, buffer=nl.psum)

            for k_idx in nl.sequential_range(num_k_tiles):
                k_base = k_idx * TILE_K

                # Load A^T as 3D: [K_HALF, 2, m_size]
                # Row 0 of dim-1: K indices [k_base, k_base+K_HALF)
                # Row 1 of dim-1: K indices [k_base+K_HALF, k_base+TILE_K)
                a_tile = nl.ndarray(
                    (K_HALF, 2, m_size), dtype=a_t_hbm.dtype, buffer=nl.sbuf
                )
                nisa.dma_copy(
                    dst=a_tile[:, 0, :],
                    src=a_t_hbm[
                        k_base : k_base + K_HALF,
                        m_start : m_start + m_size,
                    ],
                )
                nisa.dma_copy(
                    dst=a_tile[:, 1, :],
                    src=a_t_hbm[
                        k_base + K_HALF : k_base + TILE_K,
                        m_start : m_start + m_size,
                    ],
                )

                # Load B as 3D: [K_HALF, 2, n_size]
                b_tile = nl.ndarray(
                    (K_HALF, 2, n_size), dtype=b_hbm.dtype, buffer=nl.sbuf
                )
                nisa.dma_copy(
                    dst=b_tile[:, 0, :],
                    src=b_hbm[
                        k_base : k_base + K_HALF,
                        n_start : n_start + n_size,
                    ],
                )
                nisa.dma_copy(
                    dst=b_tile[:, 1, :],
                    src=b_hbm[
                        k_base + K_HALF : k_base + TILE_K,
                        n_start : n_start + n_size,
                    ],
                )

                # double_row nc_matmul: processes both rows of dim-1
                # simultaneously, accumulating into same PSUM.
                # Equivalent to two K_HALF matmuls in one instruction.
                nisa.nc_matmul(
                    dst=result_psum,
                    stationary=a_tile,
                    moving=b_tile,
                    perf_mode=matmul_perf_mode.double_row,
                )

            # Move PSUM -> SBUF (as BF16) -> HBM
            result_sbuf = nl.ndarray(
                (m_size, n_size), dtype=nl.bfloat16, buffer=nl.sbuf
            )
            nisa.tensor_copy(dst=result_sbuf, src=result_psum)
            nisa.dma_copy(
                dst=c_hbm[m_start : m_start + m_size, n_start : n_start + n_size],
                src=result_sbuf,
            )

    return c_hbm


@nki.jit
def nki_matmul_fp8_no_double_row_kernel(a_t_hbm, b_hbm):
    """FP8 Tiled GEMM WITHOUT double_row: C[M,N] = A[M,K] @ B[K,N].

    Same FP8 compute path but without double_row perf_mode.
    Used as a control to isolate the double_row throughput gain.

    Args:
        a_t_hbm: A transposed, shape [K, M], in HBM. dtype: FP8.
        b_hbm:   B, shape [K, N], in HBM. dtype: FP8.

    Returns:
        c_hbm: C (output), shape [M, N], dtype BF16, allocated in HBM.
    """
    K = a_t_hbm.shape[0]
    M = a_t_hbm.shape[1]
    N = b_hbm.shape[1]

    c_hbm = nl.ndarray((M, N), dtype=nl.bfloat16, buffer=nl.hbm)

    num_k_tiles = K // TILE_K
    num_m_tiles = (M + TILE_M - 1) // TILE_M
    num_n_tiles = (N + TILE_N - 1) // TILE_N

    for m_tile_idx in nl.affine_range(num_m_tiles):
        m_start = m_tile_idx * TILE_M
        m_size = min(M - m_start, TILE_M)

        for n_tile_idx in nl.affine_range(num_n_tiles):
            n_start = n_tile_idx * TILE_N
            n_size = min(N - n_start, TILE_N)

            result_psum = nl.ndarray((m_size, n_size), dtype=nl.float32, buffer=nl.psum)

            for k_idx in nl.sequential_range(num_k_tiles):
                a_tile = nl.ndarray(
                    (TILE_K, m_size), dtype=a_t_hbm.dtype, buffer=nl.sbuf
                )
                nisa.dma_copy(
                    dst=a_tile,
                    src=a_t_hbm[
                        k_idx * TILE_K : (k_idx + 1) * TILE_K,
                        m_start : m_start + m_size,
                    ],
                )

                b_tile = nl.ndarray((TILE_K, n_size), dtype=b_hbm.dtype, buffer=nl.sbuf)
                nisa.dma_copy(
                    dst=b_tile,
                    src=b_hbm[
                        k_idx * TILE_K : (k_idx + 1) * TILE_K,
                        n_start : n_start + n_size,
                    ],
                )

                # FP8 nc_matmul WITHOUT double_row (baseline for comparison)
                nisa.nc_matmul(
                    dst=result_psum,
                    stationary=a_tile,
                    moving=b_tile,
                )

            result_sbuf = nl.ndarray(
                (m_size, n_size), dtype=nl.bfloat16, buffer=nl.sbuf
            )
            nisa.tensor_copy(dst=result_sbuf, src=result_psum)
            nisa.dma_copy(
                dst=c_hbm[m_start : m_start + m_size, n_start : n_start + n_size],
                src=result_sbuf,
            )

    return c_hbm


@nki.jit
def nki_matmul_fp8_dr_ap_kernel(a_t_hbm, b_hbm):
    """FP8 GEMM with double_row via .ap() view -- zero DMA overhead.

    Loads tiles as standard 2D [TILE_K, free] with a SINGLE DMA per tile
    (identical to the no-double_row path), then uses .ap() access patterns
    to present a [K_HALF, 2, free] view to nc_matmul for double_row mode.

    This is the QKV CTE pattern from nki-library: the data layout in SBUF
    is flat 2D, and the 3D interpretation is purely a view/metadata operation
    with zero runtime cost. The Tensor Engine reads the access pattern to
    know how to stride through SBUF.

    .ap() pattern for [K_HALF, 2, free] view of a [TILE_K, free] tensor:
      [[2*free, K_HALF], [free, 2], [1, free]]
    This tells the TE:
      Level 0: K_HALF blocks, stride = 2*free (every other row pair)
      Level 1: 2 rows per block, stride = free (consecutive rows)
      Level 2: free contiguous elements

    Compared to nki_matmul_fp8_kernel (2 DMAs per tile), this kernel uses
    1 DMA per tile -- the .ap() view is free.

    Args:
        a_t_hbm: A transposed, shape [K, M], in HBM. dtype: FP8.
        b_hbm:   B, shape [K, N], in HBM. dtype: FP8.

    Returns:
        c_hbm: C (output), shape [M, N], dtype BF16, allocated in HBM.
    """
    K = a_t_hbm.shape[0]
    M = a_t_hbm.shape[1]
    N = b_hbm.shape[1]

    c_hbm = nl.ndarray((M, N), dtype=nl.bfloat16, buffer=nl.hbm)

    num_k_tiles = K // TILE_K
    num_m_tiles = (M + TILE_M - 1) // TILE_M
    num_n_tiles = (N + TILE_N - 1) // TILE_N

    for m_tile_idx in nl.affine_range(num_m_tiles):
        m_start = m_tile_idx * TILE_M
        m_size = min(M - m_start, TILE_M)

        for n_tile_idx in nl.affine_range(num_n_tiles):
            n_start = n_tile_idx * TILE_N
            n_size = min(N - n_start, TILE_N)

            result_psum = nl.ndarray((m_size, n_size), dtype=nl.float32, buffer=nl.psum)

            for k_idx in nl.sequential_range(num_k_tiles):
                # Standard 2D DMA load -- SINGLE copy, same as no-double_row
                a_tile = nl.ndarray(
                    (TILE_K, m_size), dtype=a_t_hbm.dtype, buffer=nl.sbuf
                )
                nisa.dma_copy(
                    dst=a_tile,
                    src=a_t_hbm[
                        k_idx * TILE_K : (k_idx + 1) * TILE_K,
                        m_start : m_start + m_size,
                    ],
                )

                b_tile = nl.ndarray((TILE_K, n_size), dtype=b_hbm.dtype, buffer=nl.sbuf)
                nisa.dma_copy(
                    dst=b_tile,
                    src=b_hbm[
                        k_idx * TILE_K : (k_idx + 1) * TILE_K,
                        n_start : n_start + n_size,
                    ],
                )

                # Create [K_HALF, 2, free] views via .ap() -- zero cost
                # The SBUF data is [TILE_K, free] contiguous.
                # .ap() pattern interprets it as [K_HALF, 2, free]:
                #   Level 0: stride=2*free, count=K_HALF  (every-other-row pairs)
                #   Level 1: stride=free, count=2          (consecutive rows)
                #   Level 2: stride=1, count=free          (contiguous elements)
                a_view = a_tile.ap(
                    pattern=[[2 * m_size, K_HALF], [m_size, 2], [1, m_size]]
                )
                b_view = b_tile.ap(
                    pattern=[[2 * n_size, K_HALF], [n_size, 2], [1, n_size]]
                )

                nisa.nc_matmul(
                    dst=result_psum,
                    stationary=a_view,
                    moving=b_view,
                    perf_mode=matmul_perf_mode.double_row,
                )

            result_sbuf = nl.ndarray(
                (m_size, n_size), dtype=nl.bfloat16, buffer=nl.sbuf
            )
            nisa.tensor_copy(dst=result_sbuf, src=result_psum)
            nisa.dma_copy(
                dst=c_hbm[m_start : m_start + m_size, n_start : n_start + n_size],
                src=result_sbuf,
            )

    return c_hbm


@nki.jit
def nki_matmul_fp8_dr_dma_ap_kernel(a_t_hbm, b_hbm):
    """FP8 GEMM with double_row via single .ap() DMA gather.

    Uses a single DMA with 3-level .ap() patterns on BOTH source (HBM) and
    destination (SBUF) to load two K-halves into interleaved [K_HALF, 2, free]
    layout in one shot.

    This is the MLP CTE quantized down-projection pattern from nki-library
    (mlp_cte_projection.py lines 354-376). The DMA engine handles the
    gather (strided read from HBM) and scatter (interleaved write to SBUF)
    in a single instruction.

    Source .ap() pattern for a_t_hbm [K, M]:
      [[M, K_HALF], [K_HALF*M, 2], [1, m_size]]
    This gathers:
      Level 0: K_HALF rows, stride M (contiguous K rows)
      Level 1: 2 blocks separated by K_HALF*M (second K half)
      Level 2: m_size contiguous M elements

    Dest .ap() pattern for SBUF [K_HALF, 2, m_size]:
      [[2*m_size, K_HALF], [m_size, 2], [1, m_size]]

    Args:
        a_t_hbm: A transposed, shape [K, M], in HBM. dtype: FP8.
        b_hbm:   B, shape [K, N], in HBM. dtype: FP8.

    Returns:
        c_hbm: C (output), shape [M, N], dtype BF16, allocated in HBM.
    """
    K = a_t_hbm.shape[0]
    M = a_t_hbm.shape[1]
    N = b_hbm.shape[1]

    c_hbm = nl.ndarray((M, N), dtype=nl.bfloat16, buffer=nl.hbm)

    num_k_tiles = K // TILE_K
    num_m_tiles = (M + TILE_M - 1) // TILE_M
    num_n_tiles = (N + TILE_N - 1) // TILE_N

    for m_tile_idx in nl.affine_range(num_m_tiles):
        m_start = m_tile_idx * TILE_M
        m_size = min(M - m_start, TILE_M)

        for n_tile_idx in nl.affine_range(num_n_tiles):
            n_start = n_tile_idx * TILE_N
            n_size = min(N - n_start, TILE_N)

            result_psum = nl.ndarray((m_size, n_size), dtype=nl.float32, buffer=nl.psum)

            for k_idx in nl.sequential_range(num_k_tiles):
                k_base = k_idx * TILE_K

                # Allocate 3D SBUF tiles
                a_tile = nl.ndarray(
                    (K_HALF, 2, m_size), dtype=a_t_hbm.dtype, buffer=nl.sbuf
                )
                b_tile = nl.ndarray(
                    (K_HALF, 2, n_size), dtype=b_hbm.dtype, buffer=nl.sbuf
                )

                # Single DMA with .ap() on both src and dst:
                # Gathers two K-halves from HBM, scatters into [K_HALF, 2, free]
                nisa.dma_copy(
                    src=a_t_hbm.ap(
                        pattern=[[M, K_HALF], [K_HALF * M, 2], [1, m_size]],
                        offset=k_base * M + m_start,
                    ),
                    dst=a_tile.ap(
                        pattern=[[2 * m_size, K_HALF], [m_size, 2], [1, m_size]],
                        offset=0,
                    ),
                )

                nisa.dma_copy(
                    src=b_hbm.ap(
                        pattern=[[N, K_HALF], [K_HALF * N, 2], [1, n_size]],
                        offset=k_base * N + n_start,
                    ),
                    dst=b_tile.ap(
                        pattern=[[2 * n_size, K_HALF], [n_size, 2], [1, n_size]],
                        offset=0,
                    ),
                )

                nisa.nc_matmul(
                    dst=result_psum,
                    stationary=a_tile,
                    moving=b_tile,
                    perf_mode=matmul_perf_mode.double_row,
                )

            result_sbuf = nl.ndarray(
                (m_size, n_size), dtype=nl.bfloat16, buffer=nl.sbuf
            )
            nisa.tensor_copy(dst=result_sbuf, src=result_psum)
            nisa.dma_copy(
                dst=c_hbm[m_start : m_start + m_size, n_start : n_start + n_size],
                src=result_sbuf,
            )

    return c_hbm
