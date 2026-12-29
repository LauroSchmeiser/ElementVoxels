#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <iostream>
#include "ChunkRenderer.h"
#include "FixedGridChunkManager.h"
#include "SunBillboard.h"
#include <tracy/Tracy.hpp>
#include "tracy/TracyOpenGL.hpp"
#include "../../../extern/meshoptimizer-1.3/src/meshoptimizer.h"

#ifndef TRACY_GPU_ENABLED
#define TRACY_CPU_ZONE(nameStr) ZoneScopedN(nameStr)
#define TRACY_GPU_ZONE(nameStr) TracyGpuZone(nameStr)
#endif

namespace gl3 {
    ChunkRenderer::ChunkRenderer(FixedGridChunkManager* chunkMgr) {
        chunkManager=chunkMgr;
    }

    void ChunkRenderer::initialize() {
        MAX_CHUNKS_GPU = static_cast<int>(chunkManager->maxChunksGpu());

        marchingCubesShader = std::make_unique<Shader>("shaders/marching_cubes.comp");
        commitChunkMeshShader = std::make_unique<Shader>("shaders/commit_chunk_mesh.comp");
        setupSSBOsAndTables();
        setupLightSSBOs();
        setupChunkBatchBuffers(MAX_CHUNKS_GPU);
        fluidMarchingCubesShader = std::make_unique<Shader>("shaders/fluid_marching_cubes.comp");
        setupFluidBatchBuffers(MAX_CHUNKS_GPU);
    }

    void ChunkRenderer::setupSSBOsAndTables() {
        // Prepare SSBOs and static tables

        constexpr double bytesPerMiB = 1024.0 * 1024.0;
        GLint64 voxelRingBytes = 0;

        for (auto& slot : voxelUploadRing) {
            glGenBuffers(1, &slot.buffer);
            glBindBuffer(GL_SHADER_STORAGE_BUFFER, slot.buffer);
            glBufferData(GL_SHADER_STORAGE_BUFFER,
                         voxelCount * sizeof(CpuVoxelStd430),
                         nullptr,
                         GL_DYNAMIC_DRAW);

            GLint64 bufferBytes = 0;
            glGetBufferParameteri64v(GL_SHADER_STORAGE_BUFFER, GL_BUFFER_SIZE, &bufferBytes);
            voxelRingBytes += bufferBytes;
        }

        TracyPlot("GPU sbuffer: voxel ring (MiB)", voxelRingBytes / bytesPerMiB);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
        ssboVoxels = voxelUploadRing[0].buffer;

        // 1: edge table SSBO
        glGenBuffers(1, &ssboEdgeTable);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssboEdgeTable);
        glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(edgeTableCPU), edgeTableCPU, GL_STATIC_DRAW);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, ssboEdgeTable);

        // 2: tri table SSBO
        glGenBuffers(1, &ssboTriTable);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssboTriTable);
        glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(triTableCPU), triTableCPU, GL_STATIC_DRAW);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, ssboTriTable);

        // 3: atomic counter (SSBO containing uint vertexCounter)
        glGenBuffers(1, &ssboCounter);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssboCounter);
        unsigned int zero[2] = {0u, 0u};
        glBufferData(GL_SHADER_STORAGE_BUFFER, COUNTER_BYTES, zero, GL_DYNAMIC_DRAW);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, ssboCounter);


        /*  // 4: triangles SSBO (output)
          glGenBuffers(1, &ssboTriangles);
          glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssboTriangles);
          glBufferData(GL_SHADER_STORAGE_BUFFER, maxVerts * sizeof(OutVertex), nullptr, GL_DYNAMIC_DRAW);
          glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, ssboTriangles);*/

        //5 particle ssbo
        //  glGenBuffers(1, &particleSSBO);

        //6 fieldbits ssbo
        //   glGenBuffers(1, &fieldBitsSSBO);

    }

    void ChunkRenderer::resolvePendingVertexCounts()
    {
        pollOverflowJobs();
        if (pendingCountChunks.empty()) return;

        size_t writeIdx = 0;
        for (size_t i = 0; i < pendingCountChunks.size(); ++i) {
            Chunk* chunk = pendingCountChunks[i];
            if (chunk->isCleared) {
                continue;
            }
            bool resolved = tryResolveChunkVertexCount(chunk);
            if (!resolved) {
                pendingCountChunks[writeIdx++] = chunk;
            }
        }
        pendingCountChunks.resize(writeIdx);
    }

    void ChunkRenderer::releaseLodSnapshot(Chunk* chunk)
    {
        if (!chunk || chunk->lodSnapshotSlot == UINT32_MAX) return;

        const uint32_t index =
                chunk->lodSnapshotSlot - static_cast<uint32_t>(MAX_CHUNKS_GPU);

        if (index < LOD_SNAPSHOT_COUNT && lodSnapshotOwners[index] == chunk) {
            lodSnapshotOwners[index] = nullptr;
        }

        chunk->lodSnapshotSlot = UINT32_MAX;
        chunk->lodFade = 1.0f;
    }

    void ChunkRenderer::updateLodTransitions(float dt)
    {
        for (uint32_t i = 0; i < LOD_SNAPSHOT_COUNT; ++i) {
            Chunk* chunk = lodSnapshotOwners[i];
            if (!chunk) continue;

            if (chunk->isCleared || !chunk->voxelData || !chunk->gpuCache.isValid ||
                chunk->gpuSlot != lodSnapshotSourceSlots[i] ||
                chunk->lodSnapshotSlot != static_cast<uint32_t>(MAX_CHUNKS_GPU) + i) {
                lodSnapshotOwners[i] = nullptr;
                continue;
            }

            if (chunk->meshDirty && !chunk->lodOnlyDirty) {
                releaseLodSnapshot(chunk);
                continue;
            }

            chunk->lodFade = glm::min(
                    1.0f,
                    chunk->lodFade + glm::max(dt, 0.0f) / 0.4f
            );

            if (chunk->lodFade >= 1.0f) {
                releaseLodSnapshot(chunk);
            }
        }
    }

    bool ChunkRenderer::captureLodSnapshot(Chunk* chunk)
    {
        updateLodTransitions(0.0f);

        uint32_t index = 0;
        while (index < LOD_SNAPSHOT_COUNT && lodSnapshotOwners[index]) ++index;
        if (index == LOD_SNAPSHOT_COUNT) return false;

        const uint32_t slot = static_cast<uint32_t>(MAX_CHUNKS_GPU) + index;
        const GLsizeiptr vertexBytes =
                static_cast<GLsizeiptr>(CHUNK_MAX_VERTS * sizeof(OutVertexStd430));

        const GLintptr sourceVertex = static_cast<GLintptr>(chunk->gpuSlot) * vertexBytes;
        const GLintptr targetVertex = static_cast<GLintptr>(slot) * vertexBytes;
        const GLintptr sourceCommand =
                static_cast<GLintptr>(chunk->gpuSlot) * sizeof(DrawArraysIndirectCommand);
        const GLintptr targetCommand =
                static_cast<GLintptr>(slot) * sizeof(DrawArraysIndirectCommand);

        DrawArraysIndirectCommand command{};
        command.instanceCount = 1;
        command.first = slot * static_cast<uint32_t>(CHUNK_MAX_VERTS);
        command.baseInstance = chunk->gpuSlot;

        glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);

        glBindBuffer(GL_COPY_READ_BUFFER, globalChunkVertexBuffer);
        glBindBuffer(GL_COPY_WRITE_BUFFER, globalChunkVertexBuffer);
        glCopyBufferSubData(
                GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER,
                sourceVertex, targetVertex, vertexBytes
        );

        glBindBuffer(GL_COPY_READ_BUFFER, chunkIndirectBuffer);
        glBindBuffer(GL_COPY_WRITE_BUFFER, chunkIndirectBuffer);
        glBufferSubData(GL_COPY_WRITE_BUFFER, targetCommand, sizeof(command), &command);
        glCopyBufferSubData(
                GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER,
                sourceCommand, targetCommand, sizeof(command.count)
        );

        if (chunk->hasFluid) {
            const GLsizeiptr fluidVertexBytes =
                    static_cast<GLsizeiptr>(
                            FLUID_CHUNK_MAX_VERTS * sizeof(OutVertexStd430)
                    );

            const GLintptr sourceFluid =
                    static_cast<GLintptr>(chunk->gpuSlot) * fluidVertexBytes;

            const GLintptr targetFluid =
                    static_cast<GLintptr>(slot) * fluidVertexBytes;

            glBindBuffer(GL_COPY_READ_BUFFER, globalFluidVertexBuffer);
            glBindBuffer(GL_COPY_WRITE_BUFFER, globalFluidVertexBuffer);

            glCopyBufferSubData(
                    GL_COPY_READ_BUFFER,
                    GL_COPY_WRITE_BUFFER,
                    sourceFluid,
                    targetFluid,
                    fluidVertexBytes
            );

            DrawArraysIndirectCommand fluidCommand{};
            fluidCommand.instanceCount = 1;
            fluidCommand.first = slot * static_cast<uint32_t>(FLUID_CHUNK_MAX_VERTS);
            fluidCommand.baseInstance = chunk->gpuSlot;

            glBindBuffer(GL_COPY_READ_BUFFER, fluidIndirectBuffer);
            glBindBuffer(GL_COPY_WRITE_BUFFER, fluidIndirectBuffer);

            glBufferSubData(
                    GL_COPY_WRITE_BUFFER,
                    targetCommand,
                    sizeof(fluidCommand),
                    &fluidCommand
            );

            glCopyBufferSubData(
                    GL_COPY_READ_BUFFER,
                    GL_COPY_WRITE_BUFFER,
                    sourceCommand,
                    targetCommand,
                    sizeof(fluidCommand.count)
            );
        }

        glBindBuffer(GL_COPY_READ_BUFFER, 0);
        glBindBuffer(GL_COPY_WRITE_BUFFER, 0);

        lodSnapshotOwners[index] = chunk;
        lodSnapshotSourceSlots[index] = chunk->gpuSlot;
        chunk->lodSnapshotSlot = slot;
        chunk->lodFade = 0.0f;
        return true;
    }

    bool ChunkRenderer::requestChunkMesh(Chunk* chunk, int lod)
    {
        if (!chunk || !chunk->voxelData || chunk->isCleared ||
            chunk->gpuSlot == FixedGridChunkManager::INVALID_GPU_SLOT ||
            chunk->gpuSlot >= static_cast<uint32_t>(MAX_CHUNKS_GPU)) {
            throw std::runtime_error("Invalid chunk passed to mesh rebuild");
        }

        if (!ssboVoxels || !ssboCounter || !chunkIndirectBuffer ||
            !globalChunkVertexBuffer) {
            throw std::runtime_error("Chunk renderer is not initialized");
        }

        if (chunk->lodOnlyDirty && chunk->gpuCache.isValid) {
            if (chunk->currentLod == lod) {
                chunk->meshDirty = false;
                chunk->lodOnlyDirty = false;
                return true;
            }

            if (chunk->lodSnapshotSlot != UINT32_MAX ||
                !captureLodSnapshot(chunk)) {
                return false;
            }
        } else {
            releaseLodSnapshot(chunk);
        }

        chunk->pendingLod = lod;
        generateChunkMesh(chunk, lodToStep(lod));
        chunk->lodOnlyDirty = false;
        return true;
    }

    void ChunkRenderer::generateChunkMesh(Chunk* chunk, int lodStep)
    {
        TRACY_CPU_ZONE("ChunkRenderer::generateChunkMesh");
        TRACY_GPU_ZONE("generateChunks");
        if (ssboVoxels == 0 || ssboCounter == 0 || chunkIndirectBuffer == 0 || globalChunkVertexBuffer == 0) {
            std::cout << "ChunkRenderer not initialized properly\n";
            return;
        }

        if (!chunk || !chunk->voxelData || chunk->isCleared) {
            return;
        }
        if (chunk->gpuSlot == FixedGridChunkManager::INVALID_GPU_SLOT ||
            chunk->gpuSlot >= static_cast<uint32_t>(MAX_CHUNKS_GPU)) {
            chunk->meshDirty = true;
            chunk->queuedForRebuild = false;
            return;
        }

        if (lodStep < 1) lodStep = 1;

        if (chunk->isCleared) {
            DrawArraysIndirectCommand cmd{};
            cmd.count = 0;
            chunk->gpuCache.vertexCount = 0;
            cmd.instanceCount = 1;
            cmd.first = chunk->gpuSlot * (uint32_t)CHUNK_MAX_VERTS;
            cmd.baseInstance = chunk->gpuSlot;

            glBindBuffer(GL_DRAW_INDIRECT_BUFFER, chunkIndirectBuffer);
            glBufferSubData(GL_DRAW_INDIRECT_BUFFER,
                            chunk->gpuSlot * sizeof(DrawArraysIndirectCommand),
                            sizeof(DrawArraysIndirectCommand),
                            &cmd);
            glBindBuffer(GL_DRAW_INDIRECT_BUFFER, 0);

            chunk->gpuCache.isValid = true;
            chunk->meshDirty = false;
            return;
        }

        glm::vec3 chunkOrigin(
                chunk->coord.x * CHUNK_SIZE * gl3::VOXEL_SIZE,
                chunk->coord.y * CHUNK_SIZE * gl3::VOXEL_SIZE,
                chunk->coord.z * CHUNK_SIZE * gl3::VOXEL_SIZE
        );

        marchingCubesShader->use();
        chunk->gpuCache.solidMeshVersion++;

        //uploadVoxelChunk(*chunk, nullptr);

        resetAtomicCounter();
        setComputeUniforms(chunkOrigin, *marchingCubesShader);

        marchingCubesShader->setUInt("uChunkSlot", 0u);
        marchingCubesShader->setUInt("uChunkMaxVerts", scratchMaxVerts);
        marchingCubesShader->setInt("uLodStep", lodStep);
        marchingCubesShader->setFloat("uNormalH", 0.5f * (float)lodStep);

        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, ssboVoxels);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, ssboEdgeTable);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, ssboTriTable);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, ssboCounter);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, scratchVertexBuffer);

        int cellsPerAxis = ((DIM - 1) + (lodStep - 1)) / lodStep;
        if (cellsPerAxis < 1) cellsPerAxis = 1;
        int groups = (cellsPerAxis + 7) / 8;

        glDispatchCompute(groups, groups, groups);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT |
                        GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT |
                        GL_COMMAND_BARRIER_BIT);

        commitScratchMesh(chunk, false, chunk->gpuCache.isValid);
        ensureCounterReadbackBuffer(chunk);

        glBindBuffer(GL_COPY_READ_BUFFER, ssboCounter);
        glBindBuffer(GL_COPY_WRITE_BUFFER, chunk->gpuCache.counterReadbackBuffer);
        glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 0, 0, COUNTER_BYTES);
        glBindBuffer(GL_COPY_READ_BUFFER, 0);
        glBindBuffer(GL_COPY_WRITE_BUFFER, 0);

        if (chunk->gpuCache.counterFence != 0) {
            glDeleteSync(chunk->gpuCache.counterFence);
            chunk->gpuCache.counterFence = 0;
        }
        chunk->gpuCache.counterFence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);

        if (!chunk->gpuCache.hasPendingCount) {
            chunk->gpuCache.hasPendingCount = true;
            pendingCountChunks.push_back(chunk);
        }

        if (!chunk->gpuCache.isValid) {
            chunk->terrainFade = 0.0f;
        }

        chunk->gpuCache.isValid = true;
        chunk->meshDirty = false;
        chunk->currentLod = (lodStep == 1) ? 0 : (int)std::log2((double)lodStep);
        chunk->pendingLod = -1;
    }

    void ChunkRenderer::commitScratchMesh(Chunk* chunk, bool fluid, bool keepOnOverflow)
    {
        const uint32_t budget = fluid ? static_cast<uint32_t>(FLUID_CHUNK_MAX_VERTS)
                                      : static_cast<uint32_t>(CHUNK_MAX_VERTS);

        commitChunkMeshShader->use();
        commitChunkMeshShader->setUInt("uSlot", chunk->gpuSlot);
        commitChunkMeshShader->setUInt("uDestBase", chunk->gpuSlot * budget);
        commitChunkMeshShader->setUInt("uBudget", budget);
        commitChunkMeshShader->setUInt("uKeepOnOverflow", keepOnOverflow ? 1u : 0u);

        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, scratchVertexBuffer);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1,
                         fluid ? globalFluidVertexBuffer : globalChunkVertexBuffer);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, ssboCounter);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3,
                         fluid ? fluidIndirectBuffer : chunkIndirectBuffer);

        glDispatchCompute((budget + 63) / 64, 1, 1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT |
                        GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT |
                        GL_COMMAND_BARRIER_BIT |
                        GL_BUFFER_UPDATE_BARRIER_BIT);
    }

    void ChunkRenderer::ensureCounterReadbackBuffer(Chunk* chunk)
    {
        if (chunk->gpuCache.counterReadbackBuffer != 0) return;

        glGenBuffers(1, &chunk->gpuCache.counterReadbackBuffer);
        glBindBuffer(GL_COPY_WRITE_BUFFER, chunk->gpuCache.counterReadbackBuffer);
        glBufferData(GL_COPY_WRITE_BUFFER, COUNTER_BYTES, nullptr, GL_STREAM_READ);
        glBindBuffer(GL_COPY_WRITE_BUFFER, 0);
    }

    bool ChunkRenderer::tryResolveChunkVertexCount(Chunk* chunk)
    {
        if (!chunk->gpuCache.hasPendingCount || !chunk->gpuCache.counterFence)
            return false;

        GLenum res = glClientWaitSync(chunk->gpuCache.counterFence, 0, 0); // non-blocking
        if (res == GL_TIMEOUT_EXPIRED)
            return false;

        uint32_t counts[2] = {0u, 0u};
        glBindBuffer(GL_COPY_READ_BUFFER, chunk->gpuCache.counterReadbackBuffer);
        void* ptr = glMapBufferRange(GL_COPY_READ_BUFFER, 0, COUNTER_BYTES, GL_MAP_READ_BIT);
        if (ptr) {
            std::memcpy(counts, ptr, COUNTER_BYTES);
            glUnmapBuffer(GL_COPY_READ_BUFFER);
        }
        glBindBuffer(GL_COPY_READ_BUFFER, 0);

        const uint32_t emitted = counts[0];
        const uint32_t requested = counts[1];
        if (requested > CHUNK_MAX_VERTS) {
            if (!startOverflowJob(chunk, false)) return false;
        } else {
            chunk->gpuCache.vertexCount = std::min(emitted, (uint32_t)CHUNK_MAX_VERTS);
        }

        glDeleteSync(chunk->gpuCache.counterFence);
        chunk->gpuCache.counterFence = 0;
        chunk->gpuCache.hasPendingCount = false;
        return true;
    }

    ChunkRenderer::VoxelUploadSlot* ChunkRenderer::tryAcquireVoxelUploadSlot()
    {
        for (size_t i = 0; i < voxelUploadRing.size(); ++i) {
            const size_t index = (nextVoxelUploadSlot + i) % voxelUploadRing.size();
            auto& slot = voxelUploadRing[index];

            if (slot.fence) {
                const GLenum result = glClientWaitSync(
                        slot.fence, GL_SYNC_FLUSH_COMMANDS_BIT, 0
                );

                if (result == GL_TIMEOUT_EXPIRED) {
                    continue;
                }

                if (result == GL_WAIT_FAILED) {
                    throw std::runtime_error("Failed to wait for voxel upload fence");
                }

                glDeleteSync(slot.fence);
                slot.fence = nullptr;
            }

            nextVoxelUploadSlot = (index + 1) % voxelUploadRing.size();
            return &slot;
        }

        return nullptr;
    }

    bool ChunkRenderer::tryRebuildChunkMeshes(Chunk* chunk, int lod)
    {
        if (!chunk || !chunk->voxelData || chunk->isCleared ||
            chunk->gpuSlot == FixedGridChunkManager::INVALID_GPU_SLOT ||
            chunk->gpuSlot >= static_cast<uint32_t>(MAX_CHUNKS_GPU)) {
            throw std::runtime_error("Invalid chunk passed to mesh rebuild");
        }

        if (!chunkManager || !ssboCounter || !chunkIndirectBuffer ||
            !globalChunkVertexBuffer || !marchingCubesShader ||
            !commitChunkMeshShader || !scratchVertexBuffer ||
            (chunk->hasFluid &&
             (!globalFluidVertexBuffer || !fluidIndirectBuffer ||
              !fluidMarchingCubesShader))) {
            throw std::runtime_error("Chunk renderer is not initialized");
        }

        if (chunk->lodOnlyDirty && chunk->gpuCache.isValid &&
            chunk->currentLod == lod) {
            chunk->meshDirty = false;
            chunk->lodOnlyDirty = false;
            return true;
        }

        VoxelUploadSlot* slot = tryAcquireVoxelUploadSlot();
        if (!slot) return false;

        ssboVoxels = slot->buffer;
        if (!ssboVoxels) {
            throw std::runtime_error("Invalid voxel upload buffer");
        }

        uploadVoxelChunk(*chunk, nullptr);

        const bool hadSolidMesh = chunk->gpuCache.isValid;
        try {
            if (!requestChunkMesh(chunk, lod)) {
                return false;
            }

            if (chunk->hasFluid) {
                generateFluidMesh(chunk, lodToStep(lod), hadSolidMesh);
            }
        } catch (...) {
            slot->fence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
            if (!slot->fence) glFinish();
            throw;
        }

        slot->fence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
        if (!slot->fence) {
            glFinish();
            throw std::runtime_error("Failed to create voxel upload fence");
        }

        return true;
    }

    void ChunkRenderer::uploadVoxelChunk(const Chunk &chunk, const glm::vec3 *overrideColor) {
        TRACY_CPU_ZONE("ChunkRenderer::UploadChunk");
        TRACY_GPU_ZONE("UploadChunk");

        if (!chunkManager) {
            std::cout << "chunkManager is null in ChunkRenderer\n";
            return;
        }

        // Temporary diagnostic: compare captures with this false and true.
        constexpr bool testGpuFinish = false;

        // Compare the increase between Tracy frame marks to count uploads per frame.
        static std::atomic<int64_t> totalUploads{0};
        TracyPlot("Chunk uploads (cumulative)",
                  totalUploads.fetch_add(1, std::memory_order_relaxed) + 1);

        const int localDIM = DIM;
        const size_t total = size_t(localDIM) * localDIM * localDIM;
        std::vector<CpuVoxelStd430> voxels;

        {
            TRACY_CPU_ZONE("Chunk upload: allocate");
            voxels.resize(total);
        }

        {
            TRACY_CPU_ZONE("Chunk upload: fill");

            for (int x = -1; x <= CHUNK_SIZE; ++x) {
                for (int y = -1; y <= CHUNK_SIZE; ++y) {
                    for (int z = -1; z <= CHUNK_SIZE; ++z) {
                        int idxX = x + 1;
                        int idxY = y + 1;
                        int idxZ = z + 1;
                        int idx = idxX + idxY * localDIM + idxZ * localDIM * localDIM;

                        const Voxel *srcVoxel = nullptr;

                        if (x == -1 || x == CHUNK_SIZE ||
                            y == -1 || y == CHUNK_SIZE ||
                            z == -1 || z == CHUNK_SIZE) {

                            ChunkCoord neighborCoord = chunk.coord;
                            int localX = x;
                            int localY = y;
                            int localZ = z;

                            if (x == -1) {
                                neighborCoord.x -= 1;
                                localX = CHUNK_SIZE - 1;
                            } else if (x == CHUNK_SIZE) {
                                neighborCoord.x += 1;
                                localX = 0;
                            }

                            if (y == -1) {
                                neighborCoord.y -= 1;
                                localY = CHUNK_SIZE - 1;
                            } else if (y == CHUNK_SIZE) {
                                neighborCoord.y += 1;
                                localY = 0;
                            }

                            if (z == -1) {
                                neighborCoord.z -= 1;
                                localZ = CHUNK_SIZE - 1;
                            } else if (z == CHUNK_SIZE) {
                                neighborCoord.z += 1;
                                localZ = 0;
                            }

                            Chunk *neighbor = chunkManager->getChunk(neighborCoord);
                            if (neighbor && neighbor->voxelData &&
                                localX >= 0 && localX <= CHUNK_SIZE &&
                                localY >= 0 && localY <= CHUNK_SIZE &&
                                localZ >= 0 && localZ <= CHUNK_SIZE) {
                                srcVoxel = &neighbor->voxels(localX, localY, localZ);
                            }
                        }

                        if (!srcVoxel) {
                            int clampX = glm::clamp(x, 0, CHUNK_SIZE);
                            int clampY = glm::clamp(y, 0, CHUNK_SIZE);
                            int clampZ = glm::clamp(z, 0, CHUNK_SIZE);
                            srcVoxel = &chunk.voxels(clampX, clampY, clampZ);
                        }

                        voxels[idx].density = srcVoxel->density;
                        voxels[idx].fluidDensity = srcVoxel->fluidDensity;
                        glm::vec3 col = overrideColor ? *overrideColor : srcVoxel->color;

                        voxels[idx].color[0] = col.r;
                        voxels[idx].color[1] = col.g;
                        voxels[idx].color[2] = col.b;
                        voxels[idx].color[3] = 1.0f;
                        voxels[idx].type = srcVoxel->type;
                        voxels[idx].material = srcVoxel->material;
                    }
                }
            }
        }

        if (testGpuFinish) {
            TRACY_CPU_ZONE("Chunk upload: glFinish");
            glFinish();
        }

        glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssboVoxels);
        {
            TRACY_CPU_ZONE("Chunk upload: glBufferSubData");
            glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0,
                            voxels.size() * sizeof(CpuVoxelStd430), voxels.data());
        }
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
    }

    void ChunkRenderer::resetAtomicCounter() {
        const unsigned int zero[2] = {0u, 0u};
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssboCounter);
        glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, COUNTER_BYTES, zero);
        // glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
    }

    void ChunkRenderer::setComputeUniforms(const glm::vec3& chunkOrigin, Shader& computeShader) {
        computeShader.use();
        computeShader.setFloat("voxelSize", gl3::VOXEL_SIZE);
        computeShader.setIVec3("voxelGridDim", glm::ivec3(DIM, DIM, DIM));

        computeShader.setVec3("gridOrigin", chunkOrigin - glm::vec3(gl3::VOXEL_SIZE));
    }

    void ChunkRenderer::setupChunkBatchBuffers(int maxChunksGpu)
    {
        MAX_CHUNKS_GPU = maxChunksGpu;
        CHUNK_MAX_VERTS = (DIM - 1) * (DIM - 1) * (DIM - 1) * 5 * 3;

        const int MAX_VERTS_PER_CHUNK = vertLimit;
        CHUNK_MAX_VERTS = std::min(
                (int)chunkMaxVertices(DIM),
                MAX_VERTS_PER_CHUNK
        );

        // Full-size scratch output for overflowing chunks (every possible cell, 5 triangles each)
        scratchMaxVerts = static_cast<uint32_t>((DIM - 1) * (DIM - 1) * (DIM - 1) * 5 * 3);
        glGenBuffers(1, &scratchVertexBuffer);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, scratchVertexBuffer);
        glBufferData(GL_SHADER_STORAGE_BUFFER,
                     static_cast<GLsizeiptr>(scratchMaxVerts) * sizeof(OutVertexStd430),
                     nullptr, GL_DYNAMIC_DRAW);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);


        // Global vertex buffer
        glGenBuffers(1, &globalChunkVertexBuffer);
        glBindBuffer(GL_ARRAY_BUFFER, globalChunkVertexBuffer);
        glBufferData(
                GL_ARRAY_BUFFER,
                (MAX_CHUNKS_GPU + LOD_SNAPSHOT_COUNT) * CHUNK_MAX_VERTS * sizeof(OutVertexStd430),
                nullptr,
                GL_DYNAMIC_DRAW
        );
        glBindBuffer(GL_ARRAY_BUFFER, 0);

        size_t size = (MAX_CHUNKS_GPU + LOD_SNAPSHOT_COUNT)
                      * CHUNK_MAX_VERTS * sizeof(OutVertexStd430);
        TracySecureAlloc(&globalChunkVertexBuffer, size);

        // Indirect command buffer
        glGenBuffers(1, &chunkIndirectBuffer);

        std::vector<DrawArraysIndirectCommand> cmds(MAX_CHUNKS_GPU + LOD_SNAPSHOT_COUNT);
        for (uint32_t s = 0; s < cmds.size(); ++s) {
            cmds[s].count = 0;
            cmds[s].instanceCount = 1;
            cmds[s].first = s * (uint32_t)CHUNK_MAX_VERTS;
            cmds[s].baseInstance = s;
        }

        glBindBuffer(GL_DRAW_INDIRECT_BUFFER, chunkIndirectBuffer);
        glBufferData(GL_DRAW_INDIRECT_BUFFER,
                     cmds.size() * sizeof(DrawArraysIndirectCommand),
                     cmds.data(),
                     GL_DYNAMIC_DRAW);
        glBindBuffer(GL_DRAW_INDIRECT_BUFFER, 0);

        //TracySecureAlloc(&chunkIndirectBuffer, cmds.size() * sizeof(DrawArraysIndirectCommand));

        // VAO setup
        glGenVertexArrays(1, &globalChunkVAO);
        glBindVertexArray(globalChunkVAO);

        glBindBuffer(GL_ARRAY_BUFFER, globalChunkVertexBuffer);

        constexpr GLsizei stride = sizeof(OutVertexStd430);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride, (void*)offsetof(OutVertexStd430, pos));
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, stride, (void*)offsetof(OutVertexStd430, normal));
        glEnableVertexAttribArray(2);
        glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, stride, (void*)offsetof(OutVertexStd430, color));
        glEnableVertexAttribArray(3);
        glVertexAttribPointer(3, 2, GL_FLOAT, GL_FALSE, stride, (void*)offsetof(OutVertexStd430, uv));
        glEnableVertexAttribArray(4);
        glVertexAttribIPointer(4, 1, GL_UNSIGNED_INT, stride, (void*)offsetof(OutVertexStd430, flags));

        glBindVertexArray(0);
        glBindBuffer(GL_ARRAY_BUFFER, 0);
    }

    void ChunkRenderer::buildAndUploadChunkLightIndexBuffer(int camCX, int camCY, int camCZ, int renderRadius)
    {
        std::vector<ChunkLightIndexGpu> chunkIdx(MAX_CHUNKS_GPU);
        for (auto& e : chunkIdx) {
            e.count = 0;
            for (int i = 0; i < 4; ++i) e.indices[i] = 0;
        }

        for (int cx = camCX - renderRadius; cx <= camCX + renderRadius; ++cx) {
            for (int cy = camCY - renderRadius; cy <= camCY + renderRadius; ++cy) {
                for (int cz = camCZ - renderRadius; cz <= camCZ + renderRadius; ++cz) {
                    Chunk* chunk = chunkManager->getChunk({cx,cy,cz});
                    if (!chunk) continue;
                    if (!chunk->voxelData ||
                        chunk->isCleared||
                        !chunk->gpuCache.isValid ||
                        chunk->gpuSlot == FixedGridChunkManager::INVALID_GPU_SLOT) {
                        continue;
                    }

                    updateChunkLights(chunk);

                    auto& dst = chunkIdx[chunk->gpuSlot];
                    int num = std::min((int)chunk->gpuCache.nearbyLights.size(), MAX_LIGHTS);
                    dst.count = (uint32_t)num;

                    for (int i = 0; i < num; ++i) {
                        const VoxelLight* L = chunk->gpuCache.nearbyLights[i];
                        dst.indices[i] = lightIndexFromPtr(L);
                    }
                }
            }
        }

        glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssboChunkLightIdx);
        glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, chunkIdx.size() * sizeof(ChunkLightIndexGpu), chunkIdx.data());
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

        // TracySecureAlloc(&ssboChunkLightIdx, chunkIdx.size() * sizeof(ChunkLightIndexGpu));

    }

    inline uint32_t ChunkRenderer::lightIndexFromPtr(const VoxelLight* ptr) const {
        const VoxelLight* base = mergedEmissiveLightPool.data();
        return (uint32_t)(ptr - base);
    }

    void ChunkRenderer::clearLightCaches()
    {
        lightSpatialHash.clear();
        flatEmissiveLightList.clear();
        mergedEmissiveLightPool.clear();
    }

    void ChunkRenderer::updateChunkLights(Chunk *chunk) {
        chunk->gpuCache.nearbyLights.clear();
        chunk->gpuCache.nearbyLights.reserve(MAX_LIGHTS);

        /*glm::vec3 chunkOrigin(
                chunk->coord.x * DIM,
                chunk->coord.y * DIM,
                chunk->coord.z * DIM
        );
        glm::vec3 chunkCenter = chunkOrigin + glm::vec3(DIM * 0.5f);*/

        glm::vec3 chunkOrigin(
                chunk->coord.x * CHUNK_SIZE * VOXEL_SIZE,
                chunk->coord.y * CHUNK_SIZE * VOXEL_SIZE,
                chunk->coord.z * CHUNK_SIZE * VOXEL_SIZE
        );
        glm::vec3 chunkCenter = chunkOrigin + glm::vec3(CHUNK_SIZE * VOXEL_SIZE * 0.5f);

        // Fast path
        if (flatEmissiveLightList.empty()) {
            chunk->gpuCache.lastLightUpdateFrame = frameCounter;
            return;
        }

        const float radiusSq = LIGHT_RADIUS_SQ;
        const int K = MAX_LIGHTS;

        // small stack arrays (K is tiny)
        std::array<const VoxelLight *, 8> bestPtrs{};   // pointer candidates
        std::array<float, 8> bestScore{};              // score = intensity / (distSq + 1)
        int bestCount = 0;

        // keep track of the current worst score index (min score)
        float worstScore = std::numeric_limits<float>::infinity();
        int worstIndex = -1;

        for (const VoxelLight *light: flatEmissiveLightList) {
            glm::vec3 d = light->pos - chunkCenter;
            float distSq = glm::dot(d, d);

            if (distSq > radiusSq) continue; // skip out-of-range lights

            // Score uses shader-like falloff (intensity divided by squared distance + 1)
            // +1 avoids division by zero and keeps near-zero distance finite
            float score = light->intensity / (distSq + 1.0f);

            if (bestCount < K) {
                // append
                bestPtrs[bestCount] = light;
                bestScore[bestCount] = score;
                ++bestCount;

                // find new worst
                worstScore = bestScore[0];
                worstIndex = 0;
                for (int i = 1; i < bestCount; ++i) {
                    if (bestScore[i] < worstScore) {
                        worstScore = bestScore[i];
                        worstIndex = i;
                    }
                }
            } else {
                // replace worst if this one has a higher score
                if (score > worstScore) {
                    bestPtrs[worstIndex] = light;
                    bestScore[worstIndex] = score;

                    // recompute worst (small K)
                    worstScore = bestScore[0];
                    worstIndex = 0;
                    for (int i = 1; i < K; ++i) {
                        if (bestScore[i] < worstScore) {
                            worstScore = bestScore[i];
                            worstIndex = i;
                        }
                    }
                }
            }
        }

        // Move found lights into chunk->gpuCache.nearbyLights sorted by descending score
        if (bestCount > 0) {
            std::vector<int> idx(bestCount);
            for (int i = 0; i < bestCount; ++i) idx[i] = i;
            // sort so highest score first
            std::sort(idx.begin(), idx.end(), [&](int a, int b) {
                return bestScore[a] > bestScore[b];
            });

            for (int i = 0; i < bestCount; ++i) {
                chunk->gpuCache.nearbyLights.push_back(const_cast<VoxelLight *>(bestPtrs[idx[i]]));
            }
        }

        chunk->gpuCache.lastLightUpdateFrame = frameCounter;
    }

    void ChunkRenderer::updateLightSpatialHash() {
        lightSpatialHash.clear();
        flatEmissiveLightList.clear();
        chunkManager->forEachChunk([](Chunk* chunk) {
            if (chunk) chunk->gpuCache.nearbyLights.clear();
        });
        mergedEmissiveLightPool.clear();

        // 1) Gather raw pointers (lights stored inside chunks) and fill spatial-hash as before
        std::vector<const VoxelLight *> rawLights;
        chunkManager->forEachEmissiveChunk([this, &rawLights](Chunk *chunk) {
            for (auto &light: chunk->emissiveLights) {
                // coarse bucket size (same as before)
                ChunkCoord gridCell{
                        (int) std::floor(light.pos.x / (DIM * 2)),
                        (int) std::floor(light.pos.y / (DIM * 2)),
                        (int) std::floor(light.pos.z / (DIM * 2))
                };
                lightSpatialHash[gridCell].push_back(&light);
                rawLights.push_back(&light);
            }
        });

        // 2) If no lights, done
        if (rawLights.empty()) {
            //std::cout << "Light spatial hash updated: 0 grid cells; 0 emissive blobs\n";
            return;
        }

        // 3) Simple greedy clustering (merge lights that are spatially close)
        // Tune this merge radius. Using CHUNK_SIZE * 1.5 means lights that spill over
        // into adjacent chunks are folded into a single logical emitter.
        const float MERGE_RADIUS = DIM * VOXEL_SIZE* 1.5f;
        const float MERGE_RADIUS_SQ = MERGE_RADIUS * MERGE_RADIUS;

        std::vector<char> used(rawLights.size(), 0);
        for (size_t i = 0; i < rawLights.size(); ++i) {
            if (used[i]) continue;
            used[i] = 1;

            float totalIntensity = rawLights[i]->intensity;
            const float seedWeight = glm::max(1.0f, rawLights[i]->intensity);
            glm::vec3 accumPos = rawLights[i]->pos * seedWeight;
            glm::vec3 accumColor = rawLights[i]->color * seedWeight;
            uint32_t mergedId = rawLights[i]->id;
            int amountMerged = 1;

            for (size_t j = i + 1; j < rawLights.size(); ++j) {
                if (used[j]) continue;
                float d2 = glm::dot(rawLights[i]->pos - rawLights[j]->pos, rawLights[i]->pos - rawLights[j]->pos);
                if (d2 <= MERGE_RADIUS_SQ) {
                    used[j] = 1;
                    const VoxelLight *L = rawLights[j];
                    float w = glm::max(1.0f, L->intensity); // weight (avoid zero)
                    accumPos += L->pos * w;
                    accumColor += L->color * w;
                    totalIntensity += L->intensity;
                    amountMerged++;
                }
            }

            // construct merged light (fallbacks)
            VoxelLight merged;
            if (totalIntensity > 0.0f) {
                merged.intensity = (totalIntensity / amountMerged);
                merged.pos = accumPos / (totalIntensity > 0.0f ? totalIntensity : 1.0f);
                merged.color = accumColor / (totalIntensity > 0.0f ? totalIntensity : 1.0f);
            } else {
                // fallback: single entry (should not typically occur)
                merged = *rawLights[i];
            }
            merged.id = mergedId;

            // store into pool and push pointer into flat list
            mergedEmissiveLightPool.push_back(merged);
        }
        //std::cout<<"mergedEmissiveLightPool: "<<mergedEmissiveLightPool.size()<<"\n";

        // 4) Build final flat list of pointers into mergedEmissiveLightPool
        flatEmissiveLightList.reserve(mergedEmissiveLightPool.size());
        for (auto &m: mergedEmissiveLightPool) {
            flatEmissiveLightList.push_back(&m);
        }

        /*std::cout << "Light spatial hash updated: " << lightSpatialHash.size()
                  << " grid cells; raw=" << rawLights.size()
                  << " merged=" << mergedEmissiveLightPool.size() << " emissive blobs\n";*/
    }
    void ChunkRenderer::uploadMergedLightsToGPU()
    {
        std::vector<VoxelLightGpu> gpu;
        gpu.resize(mergedEmissiveLightPool.size());

        for (size_t i = 0; i < mergedEmissiveLightPool.size(); ++i) {
            const auto& L = mergedEmissiveLightPool[i];
            gpu[i].posIntensity = glm::vec4(L.pos, L.intensity);
            gpu[i].color        = glm::vec4(L.color, 0.0f);
        }

        glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssboLights);
        if (gpu.size() > mergedLightCapacity) {
            mergedLightCapacity = gpu.size();

            glBufferData(
                    GL_SHADER_STORAGE_BUFFER,
                    mergedLightCapacity * sizeof(VoxelLightGpu),
                    nullptr,
                    GL_DYNAMIC_DRAW
            );
        }

        if (!gpu.empty()) {
            glBufferSubData(
                    GL_SHADER_STORAGE_BUFFER,
                    0,
                    gpu.size() * sizeof(VoxelLightGpu),
                    gpu.data()
            );
        }
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
    }

    void ChunkRenderer::collectEmissiveBillboards(std::vector<SunInstance>& out,
                                                  robin_hood::unordered_set<uint32_t>& usedIds, Chunk* chunk)
    {
        if (!chunk) return;
        if (chunk->isCleared) return;
        for (const auto& light : chunk->emissiveLights) {
            if (usedIds.insert(light.id).second) {
                SunInstance inst;
                inst.position = light.pos;
                inst.scale = std::sqrt(light.intensity) * 0.5f;
                inst.color = light.color * 1.0f;
                out.push_back(inst);
            }
        }
    }
    void ChunkRenderer::collectMergedEmissiveBillboards(std::vector<SunInstance>& out)
    {
        out.reserve(out.size() + mergedEmissiveLightPool.size());
        for (const auto& light : mergedEmissiveLightPool)
        {
            SunInstance inst;

            inst.position = light.pos;
            inst.color    = light.color;

            // Whatever scaling you like
            inst.scale = std::sqrt(light.intensity) * 1.0f;

            out.push_back(inst);
        }
    }

    void ChunkRenderer::setupLightSSBOs()
    {
        glGenBuffers(1, &ssboLights);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssboLights);
        glBufferData(GL_SHADER_STORAGE_BUFFER, 4096 * sizeof(VoxelLightGpu), nullptr, GL_DYNAMIC_DRAW); // capacity
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

        glGenBuffers(1, &ssboChunkLightIdx);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssboChunkLightIdx);
        glBufferData(GL_SHADER_STORAGE_BUFFER, MAX_CHUNKS_GPU * sizeof(ChunkLightIndexGpu), nullptr, GL_DYNAMIC_DRAW);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
    }

    void ChunkRenderer::setupFluidBatchBuffers(int maxChunksGpu)
    {
        FLUID_CHUNK_MAX_VERTS = vertLimit;

        glGenBuffers(1, &globalFluidVertexBuffer);
        glBindBuffer(GL_ARRAY_BUFFER, globalFluidVertexBuffer);
        glBufferData(GL_ARRAY_BUFFER,
                     (MAX_CHUNKS_GPU + LOD_SNAPSHOT_COUNT) *
                     FLUID_CHUNK_MAX_VERTS *
                     sizeof(OutVertexStd430),
                     nullptr,
                     GL_DYNAMIC_DRAW);

        GLint64 fluidBytes = 0;
        glGetBufferParameteri64v(GL_ARRAY_BUFFER, GL_BUFFER_SIZE, &fluidBytes);
        TracyPlot("GPU buffer: fluid vertices (MiB)", fluidBytes / (1024.0 * 1024.0));

        glBindBuffer(GL_ARRAY_BUFFER, 0);

        glGenBuffers(1, &fluidIndirectBuffer);

        std::vector<DrawArraysIndirectCommand> cmds(MAX_CHUNKS_GPU + LOD_SNAPSHOT_COUNT);

        for (uint32_t s = 0; s < cmds.size(); ++s) {
            cmds[s].count = 0;
            cmds[s].instanceCount = 1;
            cmds[s].first = s * (uint32_t)FLUID_CHUNK_MAX_VERTS;
            cmds[s].baseInstance = s;
        }

        glBindBuffer(GL_DRAW_INDIRECT_BUFFER, fluidIndirectBuffer);
        glBufferData(GL_DRAW_INDIRECT_BUFFER,
                     cmds.size() * sizeof(DrawArraysIndirectCommand),
                     cmds.data(),
                     GL_DYNAMIC_DRAW);
        glBindBuffer(GL_DRAW_INDIRECT_BUFFER, 0);

        glGenVertexArrays(1, &globalFluidVAO);
        glBindVertexArray(globalFluidVAO);
        glBindBuffer(GL_ARRAY_BUFFER, globalFluidVertexBuffer);

        constexpr GLsizei stride = sizeof(OutVertexStd430);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride, (void*)offsetof(OutVertexStd430, pos));
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, stride, (void*)offsetof(OutVertexStd430, normal));
        glEnableVertexAttribArray(2);
        glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, stride, (void*)offsetof(OutVertexStd430, color));
        glEnableVertexAttribArray(3);
        glVertexAttribPointer(3, 2, GL_FLOAT, GL_FALSE, stride, (void*)offsetof(OutVertexStd430, uv));
        glEnableVertexAttribArray(4);
        glVertexAttribIPointer(4, 1, GL_UNSIGNED_INT, stride, (void*)offsetof(OutVertexStd430, flags));

        glBindVertexArray(0);
        glBindBuffer(GL_ARRAY_BUFFER, 0);
    }

    void ChunkRenderer::generateFluidMesh(Chunk* chunk, int lodStep, bool hadSolidMesh)
    {
        if (!chunk || !chunk->voxelData || chunk->isCleared) {
            return;
        }
        if (chunk->gpuSlot == FixedGridChunkManager::INVALID_GPU_SLOT ||
            chunk->gpuSlot >= static_cast<uint32_t>(MAX_CHUNKS_GPU)) {
            chunk->meshDirty = true;
            chunk->queuedForRebuild = false;
            return;
        }

        fluidMarchingCubesShader->use();
        chunk->gpuCache.fluidMeshVersion++;

        //uploadVoxelChunk(*chunk, nullptr);
        resetAtomicCounter();
        glm::vec3 chunkOrigin(
                chunk->coord.x * CHUNK_SIZE * VOXEL_SIZE,
                chunk->coord.y * CHUNK_SIZE * VOXEL_SIZE,
                chunk->coord.z * CHUNK_SIZE * VOXEL_SIZE
        );
        setComputeUniforms(chunkOrigin, *fluidMarchingCubesShader);

        fluidMarchingCubesShader->setUInt("uChunkSlot", 0u);
        fluidMarchingCubesShader->setUInt("uChunkMaxVerts", scratchMaxVerts);

        fluidMarchingCubesShader->setInt("uLodStep", lodStep);
        fluidMarchingCubesShader->setFloat(
                "uNormalH",
                0.5f * static_cast<float>(lodStep)
        );

        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, ssboVoxels);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, ssboEdgeTable);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, ssboTriTable);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, ssboCounter);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, scratchVertexBuffer);

        int cellsPerAxis = CHUNK_SIZE / lodStep;
        int groups = (cellsPerAxis + 7) / 8;

        glDispatchCompute(groups, groups, groups);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT |
                        GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT |
                        GL_COMMAND_BARRIER_BIT);

        commitScratchMesh(chunk, true, hadSolidMesh);

        ensureFluidCounterReadbackBuffer(chunk);

        glBindBuffer(GL_COPY_READ_BUFFER, ssboCounter);
        glBindBuffer(GL_COPY_WRITE_BUFFER, chunk->gpuCache.fluidCounterReadbackBuffer);
        glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 0, 0, COUNTER_BYTES);
        glBindBuffer(GL_COPY_READ_BUFFER, 0);
        glBindBuffer(GL_COPY_WRITE_BUFFER, 0);

        if (chunk->gpuCache.fluidCounterFence != 0) {
            glDeleteSync(chunk->gpuCache.fluidCounterFence);
            chunk->gpuCache.fluidCounterFence = 0;
        }
        chunk->gpuCache.fluidCounterFence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);

        if (!chunk->gpuCache.hasPendingFluidCount) {
            chunk->gpuCache.hasPendingFluidCount = true;
            pendingFluidCountChunks.push_back(chunk);
        }
    }

    void ChunkRenderer::ensureFluidCounterReadbackBuffer(Chunk* chunk)
    {
        if (chunk->gpuCache.fluidCounterReadbackBuffer != 0) return;

        glGenBuffers(1, &chunk->gpuCache.fluidCounterReadbackBuffer);
        glBindBuffer(GL_COPY_WRITE_BUFFER, chunk->gpuCache.fluidCounterReadbackBuffer);
        glBufferData(GL_COPY_WRITE_BUFFER, COUNTER_BYTES, nullptr, GL_STREAM_READ);
        glBindBuffer(GL_COPY_WRITE_BUFFER, 0);
    }

    bool ChunkRenderer::tryResolveFluidVertexCount(Chunk* chunk)
    {
        if (!chunk->gpuCache.hasPendingFluidCount || !chunk->gpuCache.fluidCounterFence)
            return false;

        GLenum res = glClientWaitSync(chunk->gpuCache.fluidCounterFence, 0, 0); // non-blocking
        if (res == GL_TIMEOUT_EXPIRED)
            return false;

        uint32_t counts[2] = {0u, 0u};
        glBindBuffer(GL_COPY_READ_BUFFER, chunk->gpuCache.fluidCounterReadbackBuffer);
        void* ptr = glMapBufferRange(GL_COPY_READ_BUFFER, 0, COUNTER_BYTES, GL_MAP_READ_BIT);
        if (ptr) {
            std::memcpy(counts, ptr, COUNTER_BYTES);
            glUnmapBuffer(GL_COPY_READ_BUFFER);
        }
        glBindBuffer(GL_COPY_READ_BUFFER, 0);

        const uint32_t emitted = counts[0];
        const uint32_t requested = counts[1];
        if (requested > FLUID_CHUNK_MAX_VERTS) {
            if (!startOverflowJob(chunk, true)) return false;
        } else {
            chunk->gpuCache.fluidVertexCount = std::min(emitted, (uint32_t)FLUID_CHUNK_MAX_VERTS);
        }

        glDeleteSync(chunk->gpuCache.fluidCounterFence);
        chunk->gpuCache.fluidCounterFence = 0;
        chunk->gpuCache.hasPendingFluidCount = false;
        return true;
    }

    void ChunkRenderer::resolvePendingFluidVertexCounts()
    {
        if (pendingFluidCountChunks.empty()) return;

        size_t writeIdx = 0;
        for (size_t i = 0; i < pendingFluidCountChunks.size(); ++i) {
            Chunk* chunk = pendingFluidCountChunks[i];
            if (chunk->isCleared) {
                continue;
            }
            bool resolved = tryResolveFluidVertexCount(chunk);
            if (!resolved) {
                pendingFluidCountChunks[writeIdx++] = chunk;
            }
        }
        pendingFluidCountChunks.resize(writeIdx);
    }

    ChunkRenderer::~ChunkRenderer() {
        for (auto& slot : voxelUploadRing) {
            if (slot.fence) {
                glDeleteSync(slot.fence);
                slot.fence = nullptr;
            }
            if (slot.buffer) {
                glDeleteBuffers(1, &slot.buffer);
                slot.buffer = 0;
            }
        }
        ssboVoxels = 0;
        if (scratchVertexBuffer) {
            glDeleteBuffers(1, &scratchVertexBuffer);
            scratchVertexBuffer = 0;
        }
        for (OverflowJob& job : overflowJobs) {
            if (job.result.valid()) job.result.wait();
            if (job.mapped) {
                glBindBuffer(GL_COPY_READ_BUFFER, job.readback);
                glUnmapBuffer(GL_COPY_READ_BUFFER);
                glBindBuffer(GL_COPY_READ_BUFFER, 0);
            }
            if (job.fence) glDeleteSync(job.fence);
            glDeleteBuffers(1, &job.readback);
        }
        overflowJobs.clear();
        for (GLuint buffer : freeOverflowReadbacks) {
            glDeleteBuffers(1, &buffer);
        }
        freeOverflowReadbacks.clear();
    }

    std::vector<OutVertexStd430> ChunkRenderer::simplifyTriangleSoup(const OutVertexStd430* soup, size_t n, size_t maxVerts)
    {
        TRACY_CPU_ZONE("ChunkRenderer::simplifyTriangleSoup");
        if (n <= maxVerts) return std::vector<OutVertexStd430>(soup, soup + n);
        std::vector<float> positions(n * 3);
        for (size_t i = 0; i < n; ++i) {
            positions[i * 3 + 0] = soup[i].pos[0];
            positions[i * 3 + 1] = soup[i].pos[1];
            positions[i * 3 + 2] = soup[i].pos[2];
        }
        std::vector<unsigned int> indices(n);
        std::vector<unsigned int> remap(n);
        const size_t uniqueCount = meshopt_generateVertexRemap(remap.data(), nullptr, n, positions.data(), n, 3 * sizeof(float));
        meshopt_remapIndexBuffer(indices.data(), nullptr, n, remap.data());
        std::vector<OutVertexStd430> welded(uniqueCount);
        meshopt_remapVertexBuffer(welded.data(), soup, n, sizeof(OutVertexStd430), remap.data());
        std::vector<float> weldedPos(uniqueCount * 3);
        for (size_t i = 0; i < uniqueCount; ++i) {
            weldedPos[i * 3 + 0] = welded[i].pos[0];
            weldedPos[i * 3 + 1] = welded[i].pos[1];
            weldedPos[i * 3 + 2] = welded[i].pos[2];
        }
        // meshopt can overshoot the target slightly, so aim below the budget and accept anything within it.
        const size_t targetIndices = ((maxVerts * 9 / 10) / 3) * 3;
        std::vector<unsigned int> simplified(indices.size());
        size_t count = 0;
        // Try a quality-preserving error first, then allow more error to reach the budget.
        for (float maxError : {0.05f, 1.0f}) {
            count = meshopt_simplify(simplified.data(), indices.data(), indices.size(),
                                     weldedPos.data(), uniqueCount, 3 * sizeof(float),
                                     targetIndices, maxError, meshopt_SimplifyLockBorder, nullptr);
            if (count <= maxVerts) break;
        }
        if (count > maxVerts) {
            std::cerr << "Chunk mesh still over budget after simplification; truncating\n";
            count = (maxVerts / 3) * 3;
        }
        std::vector<OutVertexStd430> out(count);
        for (size_t i = 0; i < count; ++i) {
            out[i] = welded[simplified[i]];
        }
        return out;
    }

    bool ChunkRenderer::startOverflowJob(Chunk* chunk, bool fluid)
    {
        TRACY_CPU_ZONE("ChunkRenderer::startOverflowJob");

        if (!chunk || !chunk->voxelData || chunk->isCleared ||
            chunk->gpuSlot == FixedGridChunkManager::INVALID_GPU_SLOT ||
            !scratchVertexBuffer || !marchingCubesShader || !fluidMarchingCubesShader) {
            return true; // nothing to upload, let the caller drop the pending state
        }

        const uint32_t version = fluid ? chunk->gpuCache.fluidMeshVersion
                                       : chunk->gpuCache.solidMeshVersion;
        for (const OverflowJob& job : overflowJobs) {
            if (job.chunk == chunk && job.fluid == fluid) {
                // Same mesh version: already in flight. Newer version: retry once the stale job is gone.
                return job.version == version;
            }
        }
        if (overflowJobs.size() >= MAX_OVERFLOW_JOBS) return false;

        VoxelUploadSlot* uploadSlot = tryAcquireVoxelUploadSlot();
        if (!uploadSlot) return false;

        ssboVoxels = uploadSlot->buffer;
        uploadVoxelChunk(*chunk, nullptr);

        // Re-run marching cubes into the full-size scratch buffer so no cell is dropped.
        Shader& shader = fluid ? *fluidMarchingCubesShader : *marchingCubesShader;
        const glm::vec3 chunkOrigin(
                chunk->coord.x * CHUNK_SIZE * gl3::VOXEL_SIZE,
                chunk->coord.y * CHUNK_SIZE * gl3::VOXEL_SIZE,
                chunk->coord.z * CHUNK_SIZE * gl3::VOXEL_SIZE
        );

        shader.use();
        resetAtomicCounter();
        setComputeUniforms(chunkOrigin, shader);
        shader.setUInt("uChunkSlot", 0u);
        shader.setUInt("uChunkMaxVerts", scratchMaxVerts);
        shader.setInt("uLodStep", 1);
        shader.setFloat("uNormalH", 0.5f);

        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, ssboVoxels);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, ssboEdgeTable);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, ssboTriTable);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, ssboCounter);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, scratchVertexBuffer);

        // Solid cells span DIM-1 per axis; fluid cells span CHUNK_SIZE per axis.
        const int cellsPerAxis = fluid ? CHUNK_SIZE : (DIM - 1);
        const int groups = (cellsPerAxis + 7) / 8;
        glDispatchCompute(groups, groups, groups);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);

        // Copy counter and full scratch output to a readback buffer on the GPU.
        // The copy is queued right after the dispatch, so later dispatches cannot overwrite it.
        GLuint readback = 0;
        if (!freeOverflowReadbacks.empty()) {
            readback = freeOverflowReadbacks.back();
            freeOverflowReadbacks.pop_back();
        } else {
            glGenBuffers(1, &readback);
            glBindBuffer(GL_COPY_WRITE_BUFFER, readback);
            glBufferData(GL_COPY_WRITE_BUFFER,
                         OVERFLOW_READBACK_VERTEX_OFFSET +
                         static_cast<GLsizeiptr>(scratchMaxVerts) * sizeof(OutVertexStd430),
                         nullptr, GL_STREAM_READ);
        }

        glBindBuffer(GL_COPY_READ_BUFFER, ssboCounter);
        glBindBuffer(GL_COPY_WRITE_BUFFER, readback);
        glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 0, 0, COUNTER_BYTES);

        glBindBuffer(GL_COPY_READ_BUFFER, scratchVertexBuffer);
        glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 0,
                            OVERFLOW_READBACK_VERTEX_OFFSET,
                            static_cast<GLsizeiptr>(scratchMaxVerts) * sizeof(OutVertexStd430));
        glBindBuffer(GL_COPY_READ_BUFFER, 0);
        glBindBuffer(GL_COPY_WRITE_BUFFER, 0);

        OverflowJob job;
        job.chunk = chunk;
        job.fluid = fluid;
        job.slot = chunk->gpuSlot;
        job.version = version;
        job.readback = readback;
        job.fence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
        overflowJobs.push_back(std::move(job));

        if (uploadSlot->fence) glDeleteSync(uploadSlot->fence);
        uploadSlot->fence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
        return true;
    }

    void ChunkRenderer::pollOverflowJobs()
    {
        TRACY_CPU_ZONE("ChunkRenderer::pollOverflowJobs");
        for (size_t i = 0; i < overflowJobs.size();) {
            OverflowJob& job = overflowJobs[i];

            if (job.state == OverflowJob::State::WaitingGpu) {
                if (glClientWaitSync(job.fence, 0, 0) == GL_TIMEOUT_EXPIRED) {
                    ++i;
                    continue;
                }
                glDeleteSync(job.fence);
                job.fence = nullptr;

                uint32_t counts[2] = {0u, 0u};
                glBindBuffer(GL_COPY_READ_BUFFER, job.readback);
                glGetBufferSubData(GL_COPY_READ_BUFFER, 0, COUNTER_BYTES, counts);

                size_t count = std::min<size_t>(counts[0], scratchMaxVerts);
                count -= count % 3;

                // Map the readback for the worker thread; it is unmapped once the worker is done.
                const OutVertexStd430* mapped = nullptr;
                if (count > 0) {
                    const void* ptr = glMapBufferRange(
                            GL_COPY_READ_BUFFER, OVERFLOW_READBACK_VERTEX_OFFSET,
                            static_cast<GLsizeiptr>(count * sizeof(OutVertexStd430)), GL_MAP_READ_BIT);
                    if (ptr) {
                        mapped = static_cast<const OutVertexStd430*>(ptr);
                        job.mapped = true;
                    } else {
                        count = 0;
                    }
                }
                glBindBuffer(GL_COPY_READ_BUFFER, 0);

                const size_t budget = job.fluid ? FLUID_CHUNK_MAX_VERTS : CHUNK_MAX_VERTS;
                job.result = std::async(std::launch::async, [mapped, count, budget, this] {
                    return simplifyTriangleSoup(mapped, count, budget);
                });
                job.state = OverflowJob::State::Simplifying;
            }

            if (job.state == OverflowJob::State::Simplifying &&
                job.result.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
                const std::vector<OutVertexStd430> simplified = job.result.get();

                if (job.mapped) {
                    glBindBuffer(GL_COPY_READ_BUFFER, job.readback);
                    glUnmapBuffer(GL_COPY_READ_BUFFER);
                    glBindBuffer(GL_COPY_READ_BUFFER, 0);
                    job.mapped = false;
                }

                applyOverflowResult(job, simplified);
                freeOverflowReadbacks.push_back(job.readback);
                overflowJobs.erase(overflowJobs.begin() + static_cast<std::ptrdiff_t>(i));
                continue;
            }

            ++i;
        }
    }

    void ChunkRenderer::applyOverflowResult(const OverflowJob& job, const std::vector<OutVertexStd430>& verts)
    {
        TRACY_CPU_ZONE("ChunkRenderer::applyOverflowResult");
        Chunk* chunk = job.chunk;
        const uint32_t currentVersion = job.fluid ? chunk->gpuCache.fluidMeshVersion
                                                  : chunk->gpuCache.solidMeshVersion;
        if (chunk->isCleared || !chunk->voxelData ||
            chunk->gpuSlot != job.slot || currentVersion != job.version) {
            return; // chunk was rebuilt, unloaded or moved slot while simplifying
        }

        const uint32_t finalCount = static_cast<uint32_t>(verts.size());
        const size_t budget = job.fluid ? FLUID_CHUNK_MAX_VERTS : CHUNK_MAX_VERTS;

        const GLuint vertexBuffer = job.fluid ? globalFluidVertexBuffer : globalChunkVertexBuffer;
        const GLuint indirectBuffer = job.fluid ? fluidIndirectBuffer : chunkIndirectBuffer;
        const GLintptr vertexOffset =
                static_cast<GLintptr>(chunk->gpuSlot) * budget * sizeof(OutVertexStd430);
        const GLintptr commandOffset =
                static_cast<GLintptr>(chunk->gpuSlot) * sizeof(DrawArraysIndirectCommand);

        if (finalCount > 0) {
            glBindBuffer(GL_ARRAY_BUFFER, vertexBuffer);
            glBufferSubData(GL_ARRAY_BUFFER, vertexOffset,
                            finalCount * sizeof(OutVertexStd430), verts.data());
            glBindBuffer(GL_ARRAY_BUFFER, 0);
        }

        glBindBuffer(GL_DRAW_INDIRECT_BUFFER, indirectBuffer);
        glBufferSubData(GL_DRAW_INDIRECT_BUFFER, commandOffset, sizeof(uint32_t), &finalCount);
        glBindBuffer(GL_DRAW_INDIRECT_BUFFER, 0);

        if (job.fluid) {
            chunk->gpuCache.fluidVertexCount = finalCount;
        } else {
            chunk->gpuCache.vertexCount = finalCount;
        }

        static std::atomic<int64_t> overflowCount{0};
        TracyPlot("Chunk overflow simplifications", overflowCount.fetch_add(1, std::memory_order_relaxed) + 1);
    }

}