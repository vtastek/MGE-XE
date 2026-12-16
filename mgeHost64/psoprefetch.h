// mgeHost64 — PIPELINE PREFETCH: the startup pipeline build, compiled ahead on worker threads.
//
// Under Proton the first launch after a shader or driver change compiles every pipeline through
// vkd3d-proton and the driver: 2026-12-16 on the i5-4670K + GTX 1660S, 288 pipelines and ~220 s on the
// "Loading MGE XE..." bar, one pipeline at a time on the host's main thread (Windows does the same
// build in seconds). The 336 addPipeline sites are synchronous and many use the pipeline at once, so
// they stay as they are. Instead:
//
//   RECORD  every PSO Forge creates passes through the Forge fork's gHookCreateGraphicsPso /
//           gHookCreateComputePso. The desc is kept in canonical form, its shaders as the FILE they
//           were loaded from (DIRECT3D12/<name>), and at shutdown the session's list is written to
//           mgeHost64-psorecipe.bin in the order the host asked for them.
//   REPLAY  at the next start the worker threads (one per core) build that list in order, reading the
//           shaders from their files as they are NOW, so a shader update replays the new code.
//   HAND    when the host's own addPipeline asks for a desc the workers have, it gets their pipeline
//           (waiting if a worker is on it, building it itself if no worker has started it). A desc
//           not in the recipe is built as before.
//
// The first launch with no recipe runs as before. Entries unused for 3 sessions drop out.
#pragma once

struct ID3D12Device;
struct ID3D12RootSignature;

namespace PsoPrefetch {
// After initRootSignature: installs the hooks and starts the workers on the last session's recipe.
void start(ID3D12Device* device, ID3D12RootSignature* graphicsRs, ID3D12RootSignature* computeRs);
// Before the device goes: stops the workers, writes the recipe, releases unclaimed pipelines.
// writeRecipe = false after a session that should not overwrite it.
void stop(bool writeRecipe);
// Pipelines the workers have finished / the recipe's size (the startup bar's progress).
unsigned done();
unsigned total();
// The startup bar's built count (IPC::Parameters psoBuilt): the workers raise it as they finish.
void setProgressSink(volatile unsigned* built);
}
