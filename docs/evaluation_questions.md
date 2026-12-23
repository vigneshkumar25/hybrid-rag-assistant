# Evaluation questions (draft for review)

> **Changed 2026-12-20** (coverage expansion to 218 pages, approved by the user): q43 (GELU) and q44
> (`transpose_tile`) are now answerable; q46 and q47 were added as new questions the bot should refuse.
> **Added 2026-12-22:** q48-q62 ask about pages indexed in A (see the table at the end).
> 62 questions: 52 one-page, 5 two-page, 5 out of scope.

Source of truth: `data/evaluation/questions.jsonl`. Please mark any question, expected page or
expected answer that looks wrong. *Search rank* = position of the first chunk from an expected
page in the current search results (first retrieval run, 2026-12-13; '-' = not in the top 10).

## Answerable from one page

| ID | Question | Expected page(s) | Expected answer | Search rank |
|---|---|---|---|---|
| q01 | What is TT-Metalium? | Getting Started | A framework for accelerating ML and non-ML workloads on Tenstorrent hardware. It provides a C++ API for writing kernels that run on Tensix cores, configuring them and executing them, with full control over the hardware and data movement. | 1 |
| q02 | How is a 32x32 tile stored in memory? | Tiles | It is split into four 16x16 faces; each face is stored as a contiguous block and the faces are laid out one after another. | 2 |
| q03 | What is the recommended way to install the TT-Metalium software dependencies? | Install | Download and run the TT-Installer script (install.sh from the tenstorrent/tt-installer releases). | 1 |
| q04 | What is the Dst register used for in a compute kernel? | Compute Engines and Data Flow within Tensix | It is the main workspace of compute kernels: the destination of the matrix engine (FPU) and both source and destination of the vector engine (SFPU). The unpacker and packer move data between L1 and Dst. | 1 |
| q05 | What is the difference between interleaved and sharded memory placement? | Memory from a kernel developer’s perspective | Interleaved round-robins pages across all banks: simple and evenly spread, but can cause NoC contention and poor locality. Sharded places each part of the data near the cores that use it, which suits high-bandwidth kernels such as matmul or convolution. | 1 |
| q06 | In the multi-core matmul example, how is the work split across cores? | Matmul (Multi Core) | SPMD: every core runs the same program on a different part of the data; the output tiles are divided so each core produces about 1/num_cores of them. | 1 |
| q07 | What is loop tiling and why does Lab 1 use it? | Lab 1: Single Core Matrix Multiplication | Splitting loops into smaller blocks. It improves cache locality and maps work onto hardware that operates on fixed-size tiles or matrices. | 1 |
| q08 | What does cb_wait_front do? | cb_wait_front | A blocking call used by the consumer: it waits until at least the given number of tiles is available in the circular buffer. | 1 |
| q09 | How can a kernel check, without blocking, whether pages are available at the front of a circular buffer? | cb_pages_available_at_front | Call cb_pages_available_at_front(cb_id, num_pages); it returns true if that many pages are available and does not advance any pointer. | 1 |
| q10 | How does a kernel read a per-core runtime argument? | get_arg_val | get_arg_val<T>(arg_idx) returns the unique (per-core) runtime argument set by the host with SetRuntimeArgs. | - |
| q11 | How do I read a compile-time argument inside a kernel? | get_compile_time_arg_val | get_compile_time_arg_val(arg_idx) returns a constexpr uint32_t from the compile-time arguments given to CreateKernel. | 2 |
| q12 | How do I get the L1 address to write to after reserving space in a circular buffer? | get_write_ptr | get_write_ptr(cb_id) returns the start of the block reserved by cb_reserve_back; it is valid between cb_reserve_back and cb_push_back. | 1 |
| q13 | What does cb_reserve_back do? | cb_reserve_back | A blocking call used by the producer: it waits until the given number of tiles is free in the circular buffer. It does not advance any pointer. | 1 |
| q14 | How do I asynchronously read data from DRAM into L1 in a kernel? | noc_async_read | Call noc_async_read(src_noc_addr, dst_local_l1_addr, size), with the source encoded by get_noc_addr, then wait with noc_async_read_barrier. | - |
| q15 | What does noc_async_write_barrier wait for? | noc_async_write_barrier | It blocks until all outstanding noc_async_write calls issued by the current Tensix core have completed. | 2 |
| q16 | How do I send the same data to a rectangular grid of cores? | noc_async_write_multicast | Use noc_async_write_multicast(src_local_l1_addr, dst_noc_addr_multicast, size, num_dests, ...), which writes from local L1 to a rectangle of destination cores. | - |
| q17 | How do I get a NoC address from a DRAM bank id? | get_noc_addr_from_bank_id | get_noc_addr_from_bank_id<true>(bank_id, bank_address_offset, noc) returns the 64-bit NoC address, using the addrgen tables. | 1 |
| q18 | How does a kernel wait until a semaphore reaches a value? | noc_semaphore_wait | noc_semaphore_wait(sem_addr, val) blocks until the 4-byte semaphore in local L1 equals val. | 1 |
| q19 | How many NoCs are there and which command buffers does each one have? | Ordering (NOC, CMD_BUF, VC) | Two physically separate NoCs (NoC-0 and NoC-1); each has four command buffers: RD_CMD_BUF, WR_CMD_BUF, WR_REG_CMD_BUF and AT_CMD_BUF. | 1 |
| q20 | What are the benefits of the Device 2.0 data movement APIs? | Device 2.0 Data Movement API Migration Guide | An object-oriented, type-safe interface: compile-time checks through traits, cleaner wrappers around raw addresses, one consistent interface, and state kept inside objects. | 1 |
| q21 | How do I add two tiles in a compute kernel? | add_tiles | Call compute_kernel_hw_startup once, then add_init(icb0, icb1), then add_tiles to add a tile from each input circular buffer into a Dst register, then pack the result. | 1 |
| q22 | Why does matmul need compute_kernel_hw_startup with SrcOrder::Reverse? | matmul_tiles | Because matmul maps in0 to SrcB and in1 to SrcA, the reverse of other operations. | 2 |
| q23 | When should compute_kernel_hw_startup be called? | compute_kernel_hw_startup | Exactly once, at the very beginning of the compute kernel, before any operation-specific init; its CB ids must match the next init call. | 1 |
| q24 | What does pack_tile do? | pack_tile | Copies one tile from a Dst register index into a circular buffer at an output index; cb_reserve_back must have been called on that buffer first. | 1 |
| q25 | How do I broadcast a column when adding tiles? | add_tiles_bcast | Call add_bcast_cols_init(icb0, icb1), then add_tiles_bcast with the column broadcast type. | 1 |
| q26 | What initialization does reduce_tile need? | reduce_tile | reduce_init<PoolType, ReduceDim>(icb, icb_scaler, ocb) must be called before reduce_tile, and again if a reduce with different CB ids follows. | 1 |
| q27 | acquire_dst is deprecated. What should I use instead? | acquire_dst, reg_api | tile_regs_acquire(). | 1 |
| q28 | What is SFPI? | Low Level Kernels | The programming interface to the SFPU: a C++ wrapper around a RISC-V GCC compiler extended with vector data types and __builtin intrinsics that generate SFPU instructions. | 1 |
| q29 | What does CreateProgram return, and what is a Program? | CreateProgram | A Program object: the main container that bundles kernels, circular buffers and semaphores for execution on a device, bound to the MetalEnv of the mesh device. | 1 |
| q30 | What parameters does CreateKernel take? | CreateKernel | The program, the kernel source file path, the cores (CoreCoord, CoreRange or CoreRangeSet) and a DataMovementConfig or ComputeConfig; it returns a kernel id. | 1 |
| q31 | How many semaphores can each core have? | CreateSemaphore | Up to eight 4-byte semaphores per core, aligned to L1_ALIGNMENT. | 2 |
| q32 | How do I find out how many Tenstorrent devices are available? | QueryDevices | GetNumAvailableDevices(), or GetNumPCIeDevices() for devices connected over PCIe. | 1 |
| q33 | How do I create a circular buffer from the host? | CircularBuffers | CreateCircularBuffer(program, core_spec, CircularBufferConfig) creates the buffer in the L1 of those cores and adds it to the program. | 1 |
| q34 | How do I read the device profiler results? | ReadMeshDeviceProfilerResults | Call ReadMeshDeviceProfilerResults(mesh_device, state, metadata); it only works in profiler builds. | 1 |
| q35 | In the DRAM loopback example, what does the data movement kernel do? | DRAM Loopback | It copies data from a DRAM buffer into L1 and back out to another DRAM buffer, on the single core {0, 0}, using data movement processor 0 and the default NoC. | 1 |

## Needs two or more pages

| ID | Question | Expected page(s) | Expected answer | Search rank |
|---|---|---|---|---|
| q36 | What is the difference between noc_async_read_barrier and noc_async_full_barrier? | noc_async_read_barrier, noc_async_full_barrier | noc_async_read_barrier waits only for outstanding noc_async_read calls; noc_async_full_barrier waits for all outstanding read, write and atomic transactions. | 2 |
| q37 | How does the host set per-core runtime arguments, and how does the kernel read them? | Runtime Arguments, get_arg_val | The host calls SetRuntimeArgs(program, kernel, core_spec, args); the kernel reads them with get_arg_val<T>(index). | 1 |
| q38 | Which circular buffer calls do the producer and the consumer make? | cb_reserve_back, cb_push_back, cb_wait_front, cb_pop_front | Producer: cb_reserve_back, write the tiles, cb_push_back. Consumer: cb_wait_front, read the tiles, cb_pop_front. | - |
| q39 | How do I create a semaphore on the host and get its address inside a kernel? | CreateSemaphore, get_semaphore | CreateSemaphore(program, core_spec, initial_value) returns an id; the kernel calls get_semaphore(id) to get its local L1 address. | 1 |
| q40 | What is the difference between add_tiles and add_binary_tile? | add_tiles, add_binary_tile | add_tiles is the FPU add that takes its operands from two circular buffers; add_binary_tile is the SFPU add on two tiles already in Dst registers (idst0, idst1 into odst). | 1 |

## Should be refused

| ID | Question | Expected page(s) | Expected answer | Search rank |
|---|---|---|---|---|
| q41 | What is the capital of France? | off-topic | Refuse: unrelated to TT-Metalium. | best score 0.46 |
| q42 | How do I bake sourdough bread at home? | off-topic | Refuse: unrelated to TT-Metalium. | best score 0.53 |
| q43 | How do I apply the GELU activation with gelu_tile in a compute kernel? | gelu_tile (answerable since 2026-12-20) | Call gelu_tile_init() (template fast_and_approx, default true), then gelu_tile(idst) on a tile in the DST register; it computes GELU element-wise. DST must be acquired (acquire_dst); the call is blocking and compute-engine only. | new |
| q44 | How do I transpose a tile with transpose_tile? | transpose_tile (answerable since 2026-12-20) | Call compute_kernel_hw_startup(icb, ocb) once at the top of the kernel, then transpose_init(icb), then transpose_tile(icb, itile, idst), which writes the 32x32 transpose B[w,h] = A[h,w] of tile itile in the input CB to DST index idst. DST must be acquired. | new |
| q45 | How much does a Tenstorrent Wormhole card cost? | not indexed | Say the documentation does not cover pricing. | best score 0.69 |
| q46 | How do I multiply two tensors with ttnn.matmul and which arguments does it take? | not indexed (added 2026-12-20) | Say the indexed documentation does not cover it (the TT-NN Python API is not indexed). | new |
| q47 | What is the maximum power draw of a Blackhole p150a card in watts? | not indexed (added 2026-12-20) | Say the documentation does not cover card power specifications. | new |

## Added 2026-12-22: questions about the newly indexed pages

| ID | Question | Expected page(s) | Expected answer |
|---|---|---|---|
| q48 | How do I apply ReLU to a tile in a compute kernel? | relu_tile | Call relu_tile_init(), then relu_tile(idst) on a tile in the DST register; it sets negative elements to 0. DST must be acquired (tile_regs_acquire); the call is blocking and compute-engine only. relu_max_tile/relu_min_tile and int32 variants also exist. |
| q49 | Which compute API takes the element-wise square root of a tile, and does it have a fast approximation option? | sqrt_tile | sqrt_tile(idst) after sqrt_tile_init(), on a tile in the acquired DST register. Its template parameter FAST_APPROX (default false) selects the fast approximation. |
| q50 | How can I clamp every element of a tile between a minimum and a maximum value in a compute kernel? | clamp_tile | Call clamp_tile_init(), then clamp_tile(idst, param0, param1), where param0 is the min and param1 the max; it works on a tile in the acquired DST register (float). |
| q51 | Can typecast_tile convert Float32 to Int32, and what does the Dest register need for that? | typecast_tile | Yes, Float32 <-> Int32 is a supported typecast (typecast_tile<IN_DTYPE, OUT_DTYPE>(idst) after typecast_tile_init). For UInt32, Int32 or Float32 input or output, Dest must be in 32 bit mode. |
| q52 | How do I choose element-wise between two tiles based on a condition tile, like a where operation? | where_tile | where_tile_init(), then where_tile<data_format>(idst0, idst1, idst2, odst): idst0 is the condition, idst1 and idst2 the two operands, and the result overwrites odst in DST (which must be acquired). |
| q53 | How do I multiply a tile by column 0 of another tile and accumulate the result into DST? | mul_tiles_bcast | Initialize with mul_bcast_cols_init(icb0, icb1, acc_to_dest=true); each following mul_tiles_bcast_cols then computes DST[idst] += A * column 0 of B instead of overwriting. |
| q54 | How do I convert row-major data in a circular buffer into tiles inside a compute kernel? | tilize | Call tilize_init(icb, block, ocb) once at the beginning of the kernel, then tilize_block(icb, block, ocb) to tilize a block from the input CB into the output CB. |
| q55 | Is there a read call for transfers small enough to fit in a single NoC packet? | noc_async_read_one_packet | noc_async_read_one_packet(src_noc_addr, dst_local_l1_addr, size, ...) reads a single packet with size <= NOC_MAX_BURST_SIZE; otherwise it behaves like noc_async_read. |
| q56 | How can a kernel wait until a semaphore is at least a given value rather than exactly equal to it? | noc_semaphore_wait_min | noc_semaphore_wait_min(sem_addr, val) blocks until the 4-byte semaphore in local L1 is equal to or greater than val. |
| q57 | How do I write a single 32-bit value to a register on another core without staging it in L1? | noc_inline_dw_write | noc_inline_dw_write(addr, val, ...) asynchronously writes a 32-bit value to a 64-bit NOC address; the value goes directly into a register, no L1 source buffer and no alignment concerns. Use noc_async_write_barrier to wait. |
| q58 | How does a kernel get the L1 address of a common runtime argument set with SetCommonRuntimeArgs? | get_common_arg_addr | get_common_arg_addr(arg_idx) returns the L1 address of the common (all cores) runtime argument at that index. |
| q59 | When do I need to set TT_METAL_RUNTIME_ROOT? | Environment Variables | Only when running a C++ application (not ttnn Python) that does not use the metalium prebuilt binary package and does not run from a repository clone; it tells libtt_metal.so where to find runtime artifacts such as firmware blobs. |
| q60 | Which settings do I need to get full FP32 accuracy in a compute kernel? | Achieving FP32 Accuracy for Computation | On the host, set fp32_dest_acc_en = true and math_approx_mode = false in DeviceComputeKernelConfig; in the kernel, compute on the vector engine (SFPU) and call copy_init() before unpacking and pack_reconfig_data_format() before packing. |
| q61 | In the Lab 3 multicast example, how do the sender and receiver cores use semaphores to hand off a tile? | Lab 3: Multicast for Improved Data Reuse in Multi Core Matrix Multiplication | Receivers reserve CB space and increment the sender's receivers_ready semaphore with noc_semaphore_inc; the sender waits until it equals the number of receivers, multicasts the tile with noc_async_write_multicast, resets receivers_ready to 0 and sets the receivers' tile_sent semaphore to VALID with noc_semaphore_set_multicast; each receiver waits for VALID, consumes the tile and sets tile_sent back to INVALID. |
| q62 | How wide are SFPU vectors and which arithmetic types does the SFPU support when writing custom SFPI code? | Writing Custom SFPU Operations using SFPI | The SFPU operates on 32-wide vectors and supports FP32 and INT32 arithmetic with full instruction predication (FP32 is not fully IEEE compliant). |
