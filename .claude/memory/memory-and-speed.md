---
name: memory-and-speed
description: Read this file before you measure or change the memory or the speed of the server.
metadata:
  type: project
---

- `README.md` gives the time of a request. On an Intel N100 with 3 cores, the CPU image needs more time than the length of a short recording. So for a voice assistant, propose a GPU or a faster CPU.
- `session.intra_op.allow_spinning` keeps the default of ONNX Runtime (on). For 10 s of sound, a quiet i9-13900HX takes 0.92 s with it and 1.01 s without it. On the N100, the two times are equal.
- To compare the speed of two settings, send three or four recordings of 3 to 25 s, five times each. A run of the 90 accuracy files gives no better number and takes minutes.
- A model load in glibc keeps its freed conversion buffers in the heap. `memory.model_loading` sets a low `M_MMAP_THRESHOLD` only while a model loads.
- The sessions of ONNX Runtime run without the memory arena, because the arena keeps the buffers of the longest request.
- ONNX Runtime sees all cores of the host, not the CPU limit or the pinned cores of the container. For this reason, `THREADS=0` reads `/sys/fs/cgroup/cpu.max` and the affinity set, and the smaller of the two limits wins.
- Read the memory of a process as `VmRSS` in `/proc/<pid>/status`. `wslc stats` and `docker stats` add the page cache. With all models loaded, the worker of the CPU image takes about 1.3 GB, and the main process about 90 MB without the web page.
