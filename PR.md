# [incoai/splash#1368](https://github.com/incoai/splash/pull/1368) · Pika-6 sparse attention

[Review the diff](https://github.com/incoai/splash/pull/1368/files) · [Reviewed source](https://github.com/Qiqi723/splash/tree/1862e87821997fe797e51bcc34b7cc619955dda2) · [交接与复现](HANDOFF.md)

## Scope

This PR builds on [#1361](https://github.com/incoai/splash/pull/1361) at `880f7a48`. It targets `h3/recipe-1213-on-1.8.0` because the H3 video engine is still on that branch. The diff contains only the sparse implementation, its focused tests, build targets and usage notes.

Pika-6 stays dense by default. Set `SPLASH_PIKA_SPARSE` before starting a fresh server to opt in. The trained VSA path stays separate. Original-weight forwards keep their native attention and the routing policy uses the absolute sampler step.

## Recipe and comparison

```sh
export SPLASH_PIKA_SPARSE='0.50,tau=0.7,max_sparsity=0.90,dense_steps=2,dense_head=2,dense_tail=0,dense_qkfix=1,local_t=1,local_hw=1,residual=1'
```

- Keep steps 0 and 1, blocks 0 and 1, and QKFIX blocks dense.
- On eligible blocks, score 4×4×4 video tiles per head. Apply a row-wise mean + 0.7σ threshold, protect the local neighborhood and retain the prefix. Bound the selection to 10–50% of video tiles, rounded up and subject to local coverage.
- Combine the attention over selected tokens with a token-count-weighted K/V centroid approximation for skipped tiles. This can change the output and increase peak activation memory.

For a 124-frame 832×480 request, look for `Pika-Sparse`, `video_tiles=280`, `topk=140[min=28]` and `residual=1`. The logged density estimates the upper budget. For a dense control, unset `SPLASH_PIKA_SPARSE` and restart with the same weights, request and seed.

## Verification

```sh
python3.12 dev/tools/check_architecture.py
make -j6 build/splash build/splash.metallib build/engine-tests/video-vsa-sparse build/engine-tests/video-vsa-residual
build/engine-tests/video-vsa-sparse
MTL_SHADER_VALIDATION=1 build/engine-tests/video-vsa-residual build/splash.metallib
```

On an M4 with macOS 26.7.3 and Xcode 27.1 the architecture check, builds and CPU tests passed, including all 6 × 50 routing decisions, tile budgets and activation planning. The numerical Metal test compiled and reported **SKIP** because the target branch requires an Apple10+ GPU.

Still to verify on supported hardware: run the Metal test to PASS and compare dense vs sparse generation for quality, wall time and peak memory. Full `make check` and model generation were not run for this revision. No end-to-end speedup is claimed here.
