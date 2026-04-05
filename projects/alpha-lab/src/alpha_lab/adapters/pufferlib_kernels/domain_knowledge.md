# PufferLib 4.0 CUDA Kernel Optimization -- Domain Knowledge

## Hardware: DGX Spark (NVIDIA GB10)

The target machine is a DGX Spark with the following specifications:

- **GPU**: NVIDIA GB10 -- compute capability sm_121 / sm_121a
- **GPU Memory**: 120 GB unified memory (shared between CPU and GPU)
- **CPU**: 20-core ARM Grace
- **RAM**: 119 GB total (unified with GPU memory)
- **CUDA**: 13.0 at `/usr/local/cuda/`
- **Disk**: 3.7 TB NVMe

### Critical Hardware Constraints

1. **sm_121 is a new architecture.** Not all tools support it yet. Triton's
   bundled ptxas is CUDA 12.8 and does NOT support sm_121a. Workaround:
   ```bash
   export TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas
   ```

2. **torch.compile**: Works with `default` and `reduce-overhead` backends.
   The `max-autotune` backend FAILS because of the Triton ptxas limitation above.

3. **Unified memory**: The 120 GB is shared between CPU and GPU. There is no
   separate VRAM -- GPU allocations consume the same pool as CPU allocations.
   Hard limit: never exceed 100 GB used.

4. **No discrete GPU memory copy**: Since memory is unified, there are no
   explicit host-to-device copies. Tensors are already accessible from both
   CPU and GPU, but CUDA kernels still benefit from coalesced access patterns.

## PufferLib 4.0 Architecture Overview

PufferLib 4.0 is a high-performance RL training framework. The training
pipeline executes entirely in C++/CUDA (GIL released) with this structure:

```
Python pufferl.py
  -> _C.create_pufferl(config) -> allocates all GPU tensors, builds policies
  -> loop:
       _C.rollouts(pufferl)  [C++/CUDA, GIL released]
         -> for each (buffer, horizon_step):
              copy obs/rewards/terminals to rollout buffer
              policy.forward(obs, state) -> logits, value, state_out
              sample_logits_kernel -> actions, logprobs, values
              copy actions to env
              static_vec_omp_step(vec) -> C env step (multi-threaded)

       _C.train(pufferl)  [C++/CUDA, GIL released]
         -> transpose rollout buffers {H,S,...} -> {S,H,...}
         -> for each minibatch:
              puff_advantage_cuda -> advantage estimation (V-trace)
              prio_replay_cuda -> priority sampling (multinomial)
              train_select_and_copy_cuda -> index_select + copy
              policy.forward_train(mb_obs, mb_state) -> logits, value
              PPOLoss::apply -> fused loss (forward + autograd)
              loss.backward()
              copy_gradients_to_fp32 (bf16 -> fp32)
              clip_grad_norm_
              muon.step() (Newton-Schulz in bf16)
              sync_policy_weights (fp32 -> bf16)
```

**Key characteristics:**
- bf16 working weights + fp32 master weights (mixed precision)
- CUDA graph capture for both rollout and train phases (configurable epoch)
- Muon optimizer (NOT Adam) -- Newton-Schulz spectral normalization
- V-trace advantage estimation (not plain GAE)
- Priority experience replay (PER) with importance sampling
- OMP multi-threaded vectorized C environment stepping

## CUDA Kernel Inventory (16 Kernels)

All kernel source lives in `pufferlib/extensions/cuda/`. The codebase comprises:
- `kernels.cu` (1325 lines): All 16 CUDA kernels
- `modules.cu` (657 lines): PyTorch autograd wrappers
- `ops.cuh` (274 lines): Device-only math primitives

### Compile-Time Configuration
```cpp
// Precision: bf16 by default, float32 with -DPRECISION_FLOAT
#ifdef PRECISION_FLOAT
typedef float precision_t;
#else
typedef __nv_bfloat16 precision_t;
#endif

#define PPO_THREADS 256
#define SEQ_SIZE 256
#define BLOCK_SIZE 256
#define CHECKPOINT_INTERVAL 4
#define MAX_ATN_HEADS 16
#define SELECT_COPY_THREADS 256
#define PRIO_WARP_SIZE 32
#define PRIO_BLOCK_SIZE 256

// Precision conversion macros
#define to_float(x) __bfloat162float(x)
#define from_float(x) __float2bfloat16(x)

inline int grid_size(int N) { return (N + BLOCK_SIZE - 1) / BLOCK_SIZE; }
```

### Kernel 1: mingru_gate_inference_kernel
- **File**: kernels.cu:57
- **Purpose**: Fused MinGRU gate for recurrent inference: chunk + sigmoid + lerp
- **Signature**: `(precision_t* out, precision_t* next_state, const precision_t* combined, const precision_t* state_in, int H, int B)`
- **Grid**: `grid_size(B * H)` blocks, `BLOCK_SIZE` threads
- **I/O**: combined (B, 3*H) = [hidden, gate, proj] -> out (B, H), next_state (B, H)
- **Math**: gate_sigmoid, tilde_relu, lerp, sigmoid(proj) * mingru_out
- **Notes**: Inference only, no backward needed

### Kernel 2: fused_scan_forward_kernel_checkpointed
- **File**: kernels.cu:112
- **Purpose**: Associative prefix scan for MinGRU training with sparse checkpointing
- **Signature**: `(precision_t* out, precision_t* next_state, float* a_star_buf, float* s_buf, float* log_values_buf, const precision_t* combined, const precision_t* state, int T_seq, int H, int B)`
- **Grid**: `grid_size(B * H)` blocks, `BLOCK_SIZE` threads
- **I/O**: combined (B, T, 3*H), state (B, 1, H) -> out (B, T, H), next_state (B, 1, H)
- **Math**: log_coeffs_and_values_fwd, logaddexp scan, sparse checkpointing at CHECKPOINT_INTERVAL=4
- **Notes**: Each thread processes one (b, h) element sequentially across T timesteps. This is the most compute-intensive kernel.

### Kernel 3: fused_scan_backward_kernel_checkpointed
- **File**: kernels.cu:198
- **Purpose**: Backward pass for prefix scan with checkpoint recomputation
- **Signature**: `(precision_t* grad_combined, precision_t* grad_state, const precision_t* grad_out, const precision_t* grad_next_state, const precision_t* combined, const precision_t* state, const float* a_star_buf, const float* s_buf, const float* log_values_buf, int T_seq, int H, int B)`
- **Grid**: `grid_size(B * H)` blocks, `BLOCK_SIZE` threads
- **Notes**: Loads sparse checkpoints from forward pass, recomputes intermediates in register-sized chunks of CHECKPOINT_INTERVAL. Processes T timesteps in reverse.

### Kernel 4: logcumsumexp_forward_kernel
- **File**: kernels.cu:346
- **Purpose**: Log-domain cumulative sum-exp (double-precision accumulation)
- **Signature**: `(precision_t* out, double* s_buf, const precision_t* x, int T_total, int H, int B)`
- **Grid**: `grid_size(B * H)` blocks, `BLOCK_SIZE` threads
- **Notes**: Accumulates in double precision for numerical stability

### Kernel 5: logcumsumexp_backward_kernel
- **File**: kernels.cu:372
- **Purpose**: Backward pass for logcumsumexp
- **Signature**: `(precision_t* grad_x, const precision_t* grad_out, const precision_t* x, const double* s_buf, int T_total, int H, int B)`
- **Grid**: `grid_size(B * H)` blocks, `BLOCK_SIZE` threads

### Kernel 6: ppo_loss_forward_kernel_optimized
- **File**: kernels.cu:404
- **Purpose**: Fused PPO clipped loss: policy gradient + value loss + entropy, with shared-memory block reduction
- **Signature**: 30+ parameters including logits, logstd, values_pred, actions, old_logprobs, advantages, prio, values, returns, act_sizes, num_atns, hyperparameters, strides, is_continuous
- **Grid**: `(N*T + PPO_THREADS - 1) / PPO_THREADS` blocks, `PPO_THREADS` threads
- **Notes**: Supports both discrete (MultiDiscrete) and continuous action spaces. Uses shared memory for LOSS_N=7 loss component reduction. Serial loop over action heads per thread.

### Kernel 7: ppo_loss_backward_kernel_optimized
- **File**: kernels.cu:600
- **Purpose**: Analytical gradients for PPO loss (no autograd overhead)
- **Grid**: Same as forward
- **Notes**: Outputs fp32 gradients even with bf16 inputs. Uses register arrays (MAX_ATN_HEADS=16) for per-head state.

### Kernel 8: sample_logits_kernel
- **File**: kernels.cu:853
- **Purpose**: Fused: nan_to_num + log_softmax + multinomial sampling + logprob gather + value copy
- **Signature**: `(double* actions, precision_t* logprobs, precision_t* value_out, const precision_t* logits, const precision_t* logstd, const precision_t* value, const int* act_sizes, uint64_t seed, const int64_t* offset_ptr, int num_atns, int B, int logits_stride, int logstd_stride, int value_stride, bool is_continuous)`
- **Grid**: `grid_size(B)` blocks, `BLOCK_SIZE` threads
- **Notes**: Uses cuRAND inline (Philox4_32_10) to avoid separate rand kernel. Reads RNG offset from pointer for CUDA graph compatibility. Supports strided (non-contiguous) input.

### Kernel 9: fc_max_forward_kernel
- **File**: kernels.cu:987
- **Purpose**: Fused FC -> Max for tile embedding encoder
- **Signature**: `(precision_t* out, int* argmax_indices, const precision_t* x, const float* W, const float* b, int B, int N, int D_in, int D_out)`
- **Grid**: `grid_size(B * D_out)` blocks, `BLOCK_SIZE` threads
- **Notes**: W and b are always fp32 (mixed precision). Each thread computes one (batch, d_out) element.

### Kernel 10: fc_max_backward_kernel
- **File**: kernels.cu:1022
- **Purpose**: Backward for FCMax, uses atomicAdd (requires fp32)
- **Notes**: grad_x, grad_W, grad_b always fp32. Backprops only through argmax position.

### Kernel 11: select_copy_kernel
- **File**: kernels.cu:1093
- **Purpose**: Fused minibatch select + copy for 5 data streams (obs, actions, logprobs, values+advantages+returns, prio)
- **Grid**: `dim3(mb_segs, 5)` blocks, `SELECT_COPY_THREADS` threads
- **Notes**: Uses switch on blockIdx.y to dispatch 5 different copy operations. Also computes returns = values + advantages inline.

### Kernel 12: compute_prio_adv_reduction
- **File**: kernels.cu:1134
- **Purpose**: Priority replay step 1: compute |advantages| sum per segment, raise to prio_alpha
- **Grid**: `S` blocks (one per segment), `PRIO_WARP_SIZE` threads
- **Notes**: Warp shuffle reduction. S is the number of segments in the replay buffer.

### Kernel 13: compute_prio_normalize
- **File**: kernels.cu:1159
- **Purpose**: Priority replay step 2: normalize priority weights to sum to 1
- **Grid**: 1 block, `PRIO_BLOCK_SIZE` threads
- **Notes**: Two-pass: warp reduction -> shared memory -> normalize. Single-block limitation means S must be <= PRIO_BLOCK_SIZE * PRIO_WARP_SIZE = 8192.

### Kernel 14: compute_prio_imp_weights
- **File**: kernels.cu:1197
- **Purpose**: Priority replay step 3: compute importance weights for sampled indices
- **Grid**: `(minibatch_segments + PRIO_BLOCK_SIZE - 1) / PRIO_BLOCK_SIZE` blocks
- **Notes**: Simple per-element: mb_prio[i] = pow(total_agents * probs[idx[i]], -beta)

### Kernel 15: puff_advantage_kernel (vectorized)
- **File**: kernels.cu:1302
- **Purpose**: V-trace advantage estimation with vectorized memory access (float4/uint4)
- **Grid**: `(num_steps + 255) / 256` blocks, 256 threads
- **Notes**: Each thread processes one row. Uses 16-byte vector loads (float4 for fp32, uint4 for bf16). Processes chunks from end to beginning in reverse order.

### Kernel 16: puff_advantage_kernel_scalar
- **File**: kernels.cu:1313
- **Purpose**: Scalar fallback for horizons not divisible by vector width
- **Notes**: Same logic as vectorized, but scalar element access

## Device Math Library (ops.cuh)

The `ops.cuh` header provides optimized device-only math used by the kernels:

- **softplus_fwd/bwd**: Standard softplus with threshold optimization (> 20.0 -> identity)
- **relu/relu_backward**: Standard ReLU
- **sigmoid/sigmoid_backward**: Numerically stable sigmoid using fabsf trick
- **fast_tanh**: 13-coefficient polynomial approximation (Horner's method, matches PyTorch)
- **fast_sigmoid**: Via fast_tanh: (tanh(x/2) + 1) / 2
- **tilde_relu_fwd/bwd**: MinGRU activation: x >= 0 -> x + 0.5, x < 0 -> sigmoid(x)
- **lerp/lerp_backward_{a,b,w}**: Linear interpolation with numerical stability
- **mingru_gate/mingru_gate_backward**: MinGRU gating function
- **logaddexp**: Numerically stable log(exp(a) + exp(b))
- **exp_safe**: Clamped exp to avoid overflow/underflow
- **log_coeffs_and_values_fwd/bwd**: Combined softplus-based scan coefficients for MinGRU. Optimized to compute only ONE transcendental per element pair.

## Autograd Wrappers (modules.cu)

Four operations use PyTorch's autograd:

| Class | Forward Kernel | Backward Kernel |
|-------|---------------|-----------------|
| `PrefixScan` | `fused_scan_forward_kernel_checkpointed` | `fused_scan_backward_kernel_checkpointed` |
| `LogCumsumExp` | `logcumsumexp_forward_kernel` | `logcumsumexp_backward_kernel` |
| `PPOLoss` | `ppo_loss_forward_kernel_optimized` | `ppo_loss_backward_kernel_optimized` |
| `FCMax` | `fc_max_forward_kernel` | `fc_max_backward_kernel` |

Non-autograd dispatch functions: `mingru_gate()`, `sample_logits()`,
`prio_replay_cuda()`, `train_select_and_copy_cuda()`, `puff_advantage_cuda()`.

## Build System

PufferLib builds with `setup.py`. The CUDA extension `pufferlib._C` is compiled
via `torch.utils.cpp_extension.CUDAExtension`. Key build flags:

```python
nvcc_args = [
    '-Xcompiler=-D_GLIBCXX_USE_CXX11_ABI=1',
    '-std=c++17',
    '-O3',  # in release mode
]
cxx_args = ['-std=c++17', '-fopenmp', '-O2']
```

**Important**: The setup.py does NOT specify `-arch=sm_121`. NVCC auto-detects
the GPU architecture at build time. On the DGX Spark, this results in sm_121.

To rebuild after kernel modifications:
```bash
cd /home/spark-advantage/pufferlib-4.0
pip install -e . --force-reinstall --no-deps
# or more targeted:
python setup.py build_ext --inplace --force
```

## Bottleneck Hierarchy (Expected, Needs Profiling Confirmation)

Ranked by expected time share in the training loop:

1. **MinGRU Prefix Scan** (forward + backward) -- Sequential dependency per (b,h)
   element across T timesteps. The scan cannot be parallelized across time within
   a single sequence. The checkpointing mechanism (CHECKPOINT_INTERVAL=4) trades
   recomputation for memory, adding compute overhead in the backward pass.

2. **PPO Loss** (forward + backward) -- Full batch computation with per-element
   softmax over action heads. The forward uses shared-memory reduction for 7 loss
   components. The backward recomputes softmax and policy gradient per element.

3. **Muon Optimizer** -- Newton-Schulz iteration performs 5 sequential bf16 matrix
   multiplies to approximate the matrix square root inverse. These are cuBLAS calls,
   not custom kernels, but they are in the critical path.

4. **Priority Replay** -- Three custom kernels (reduction, normalize, importance
   weights) plus one PyTorch multinomial call. The normalize kernel is single-block,
   which limits parallelism for large segment counts.

5. **V-trace Advantage** -- Each thread processes one row sequentially (horizon
   elements in reverse). Already vectorized with float4 loads for aligned horizons.

6. **Environment Stepping** -- CPU-bound C game logic. Not GPU-optimizable except
   for the squared_torch environment which runs entirely on GPU.

7. **Sample Logits** -- Per-agent sampling. One thread per batch element. Serial
   loop over action heads within each thread.

## CUDA Graph Capture Constraints

PufferLib uses CUDA graph capture for both rollout and training phases. Any kernel
modification MUST maintain CUDA graph compatibility:

1. **No dynamic memory allocation** during graph-captured regions. All tensors must
   be pre-allocated before capture begins.

2. **No CPU-GPU synchronization** during capture. No cudaDeviceSynchronize(),
   no reading tensor values on CPU, no printing from GPU.

3. **No conditional kernel launches** -- the graph topology must be fixed.

4. **Stream consistency** -- all kernels must launch on the same stream
   (`at::cuda::getCurrentCUDAStream()`).

5. **RNG state via pointer** -- the sample_logits_kernel reads its RNG offset
   from a device pointer (`offset_ptr`) so the value can change between graph
   replays without recapturing.

6. **Function signatures must not change** -- CUDA graphs record the exact kernel
   launch parameters. Changing grid size, block size, or argument count breaks
   captured graphs.

## Muon Optimizer

The Muon optimizer (`muon.h`) performs Newton-Schulz iteration to approximate
the matrix square root inverse for spectral normalization of gradients:

```
for i in range(5):
    A = G @ G^T      # bf16 matmul
    G = (15I - 10A + 3A^2) @ G / 8   # polynomial iteration
```

This involves 5 sequential bf16 matrix multiplies (via cuBLAS/torch::mm). The
matrices are sized (hidden_size x hidden_size), so for hidden_size=128, these
are small 128x128 matmuls -- likely memory-bound, not compute-bound.

Potential optimizations:
- Fuse the polynomial expression into a single kernel
- Pipeline across layers (overlap layer N's optimizer with layer N+1's backward)
- Use tensor cores directly via WMMA for the small matmuls

## Measurement Protocol

### Primary Metric: Samples Per Second (SPS)

SPS is reported by `pufferl.py` and measures the total throughput of the training
loop including both rollout (environment stepping + inference) and training
(advantage estimation + PPO loss + optimizer).

```bash
# Baseline measurement (short run)
puffer train puffer_breakout --train.total-timesteps 500000

# Longer measurement for stability
puffer train puffer_breakout --train.total-timesteps 2000000
```

The SPS value is logged to wandb and displayed in the terminal. Read it from
the training output after the first few epochs stabilize.

### Built-in Profiling

PufferLib tracks 5 timing categories:
- `rollout`: Total rollout time (inference + env step)
- `eval_gpu`: GPU inference time during rollout
- `eval_env`: Environment step time (CPU)
- `train_misc`: Non-forward training overhead (advantage, replay, select_copy)
- `train_forward`: Forward + backward + optimizer step

Enable with `--profile` flag or `profile = True` in config. These are reported
as fractions of total time.

### Kernel-Level Profiling

For individual kernel timing, use NVIDIA Nsight Systems:
```bash
nsys profile --cuda-graph-trace=node \
  --capture-range=cudaProfilerApi \
  puffer train puffer_breakout --train.total-timesteps 100000 --profile
```

Or use the built-in `profile_kernels.cu` harness (must be built for sm_121):
```bash
cd /home/spark-advantage/pufferlib-4.0
python setup.py build_profiler --env=breakout
./build/profile_kernels
```

### metrics.json Format

The evaluation harness should produce:
```json
{
  "throughput_sps": 1250000,
  "kernel_speedup": 1.15,
  "numerical_correct": true,
  "train_time_ms": 45.2,
  "rollout_time_ms": 23.1,
  "peak_gpu_mem_gb": 8.5,
  "baseline_sps": 1100000,
  "kernel_name": "fused_scan_forward_kernel_checkpointed",
  "optimization": "warp_level_reduction",
  "correctness_max_diff": 1.2e-5,
  "cuda_graph_compatible": true,
  "error": null
}
```

## Common Pitfalls

1. **bf16 precision**: All kernel computations use bf16 (precision_t = __nv_bfloat16)
   by default. Gradients are kept in fp32. Watch for precision loss in reductions.

2. **CUDA graph breakage**: Any change to kernel launch configuration (grid, block,
   shared memory) or addition of CPU-GPU sync will break CUDA graph capture.

3. **atomicAdd with bf16**: Not supported on all architectures. PufferLib uses fp32
   for all atomic operations (grad_W, grad_b in fc_max_backward).

4. **Shared memory limits**: Default 48 KB per block. The PPO loss kernel uses
   `LOSS_N * PPO_THREADS * sizeof(float)` = 7 * 256 * 4 = 7168 bytes. Safe, but
   any addition of shared memory buffers must be checked.

5. **Sequential scan dependency**: The prefix scan kernels process T timesteps
   sequentially per thread. Parallelizing across T requires algorithmic changes
   (Blelloch scan, Hillis-Steele, etc.) which may not preserve numerical behavior.

6. **Newton-Schulz convergence**: The Muon optimizer's 5 Newton-Schulz iterations
   assume convergence for well-conditioned matrices. Changing the iteration count
   or precision can cause training instability.

7. **RNG consistency**: sample_logits_kernel uses Philox4_32_10 with a device
   pointer offset. Modifying the kernel must preserve the exact RNG sequence for
   reproducibility with CUDA graphs.
