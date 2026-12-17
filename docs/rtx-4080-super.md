# RTX 4080 SUPER for CUDA

The RTX 4080 SUPER is our target for GPU NTT and CKKS key switching. It has
10,240 CUDA cores and 16 GB of GDDR6X memory. Its Ada architecture uses
CUDA compute capability 8.9, so our builds target `sm_89`.
[NVIDIA card specifications](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4080-family/)

## Threads, warps and blocks

A **thread** runs one instance of a kernel. CUDA groups 32 threads into a
**warp**. A **block** stays on one streaming multiprocessor (**SM**) while
it runs, so its threads can share temporary memory. Our NTT launches
256-thread blocks, or eight warps per block.
[CUDA programming limits](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html)

| Hardware limit | RTX 4080 SUPER |
|---|---:|
| Threads in a warp | 32 |
| Threads in one block | Up to 1,024 |
| Resident warps on one SM | Up to 48 |
| Resident threads on one SM | Up to 1,536 |
| Resident blocks on one SM | Up to 24 |

Resident threads have resources reserved and can be scheduled. A launch
can contain many more threads. Blocks wait for space as earlier blocks finish.
The card has 80 SMs, giving a theoretical ceiling of 122,880 resident
threads across the GPU. The CUDA core count describes the hardware's
arithmetic units.
[NVIDIA Ada architecture paper](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf#page=32) · [NVIDIA Ada occupancy guide](https://docs.nvidia.com/cuda/ada-tuning-guide/#occupancy)

## How threads get registers

Each SM has **65,536 registers**, each 32 bits wide. That is 256 KiB of
register storage per SM. A thread can use up to **255 registers** if the
block fits. When a 64-bit integer lives in registers, it generally
occupies two of the 32-bit registers. A thread uses its own registers.
Threads in a block can exchange values through shared memory.
[NVIDIA Ada occupancy guide](https://docs.nvidia.com/cuda/ada-tuning-guide/#occupancy)

The compiler decides how many registers each thread needs for the compiled
kernel. When the GPU admits a block, it reserves capacity for all its threads.
A quick estimate is **threads per block × registers per thread**.
Allocation granularity and shared memory also affect how many blocks fit.
[NVIDIA CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#occupancy)

## Worked example with 256 threads

| Regs / thread | Regs / block | Blocks / SM | Warps / SM |
|---|---:|---:|---:|
| 32 | 8,192 | 6 | 48 of 48 |
| 64 | 16,384 | 4 | 32 of 48 |

At 32 registers per thread, the register budget could hold eight blocks,
but the 1,536-thread limit allows six. At 64 registers per thread,
four blocks use all 65,536 registers, so the register budget is the limit.
These are estimates for the chosen numbers before any extra shared-memory
constraint. The counts illustrate the calculation and are independent of
the register counts in our compiled NTT.
[NVIDIA CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#occupancy)

## Apply the calculation to our forward NTT

The December 16 offline build for sm_89 reported **30 registers per thread**
and zero spills in both default forward kernels. Each block has 256 threads,
including the 128 that help load and store data but do no butterfly arithmetic.

| Step | Calculation | Result |
|---|---|---:|
| Registers requested per block | 256 × 30 | 7,680 |
| Blocks that fit by register count alone, before rounding | floor(65,536 ÷ 7,680) | 8 |
| Blocks allowed by the thread limit | 1,536 ÷ 256 | 6 |
| Warps in those six blocks | 6 × 8 | 48 |

The smaller limit wins. Even if allocation rounded the example up to 32
registers per thread, six blocks would fit the register budget. This tells us
the theoretical ceiling. We still need a GPU profile to see how many warps
were active and how much time they spent waiting for data.

## What to check in our NTT

- **Register pressure.** Read the compiler's `ptxas` report for the actual
  kernel. If temporary values spill, it may move them to thread-local
  memory, which can add memory traffic. Check again after changing the
  kernel or compiler.
- **Shared memory.** A 256-value tile of 64-bit coefficients takes
  2 KiB before any additional kernel scratch. Ada has 100 KiB of shared
  memory per SM, with up to 99 KiB available to one block.
- **Memory access.** Adjacent threads in our row pass load nearby addresses.
  The column pass has strided addresses. Compare timings and memory traffic
  when tuning either pass. Higher occupancy helps hide latency in some
  kernels, and execution time tells us which configuration wins.

See how the [CUDA kernels](cuda-kernel-design.md) assign coefficients to
threads. [Ada tuning guide](https://docs.nvidia.com/cuda/ada-tuning-guide/) · [Kernel source](../src/cuda/ntt_kernels.cu)
