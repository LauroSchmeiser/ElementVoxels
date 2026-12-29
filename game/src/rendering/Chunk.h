#pragma once
#undef NEAR
#undef FAR
#include <vector>
#include <memory>
#include <glad/glad.h>
#include "VoxelStructures.h"

namespace gl3 {
    struct Chunk {
        std::unique_ptr<Voxel[]> voxelData;

        static constexpr int DIM = CHUNK_SIZE + 1;

        inline Voxel& voxels(int x, int y, int z) {
            return voxelData[(x * DIM + y) * DIM + z];
        }
        inline const Voxel& voxels(int x, int y, int z) const {
            return voxelData[(x * DIM + y) * DIM + z];
        }

        bool hasEmissive = false;
        bool hasFluid = false;
        bool inEmissiveList = false;

        std::vector<VoxelLight> emissiveLights;
        bool lightingDirty = true;

        ChunkCoord coord;
        bool meshDirty = true;
        uint32_t gpuSlot = 0;
        bool queuedForRebuild = false;
        float terrainFade = 1.0f;

        int currentLod = -1;
        int pendingLod = -1;

        bool lodOnlyDirty = false;
        uint32_t lodSnapshotSlot = UINT32_MAX;
        float lodFade = 1.0f;

        struct BurnState {
            bool active = false;
            float t = 0.0f;
            float duration = 1.25f;
            glm::vec3 center = glm::vec3(0.0f);
            float radius = 0.01f;
            float noiseScale = 0.35f;
            float edgeWidth = 0.12f;
            float slowAccum = 0.0f;
        };
        BurnState burn;

        bool isCleared = false;

        struct GPUCache {
            GLuint vao = 0;
            GLuint vbo = 0;
            GLuint triangleSSBO = 0;
            uint32_t vertexCount = 0;
            bool isValid = false;
            uint64_t lastLightUpdateFrame = 15;
            std::vector<VoxelLight*> nearbyLights;
            GLuint counterReadbackBuffer = 0;
            GLsync counterFence = 0;
            uint32_t pendingVertexCount = 0;
            bool hasPendingCount = false;

            uint32_t fluidVertexCount = 0;
            uint32_t solidMeshVersion = 0;
            uint32_t fluidMeshVersion = 0;

            GLuint fluidCounterReadbackBuffer = 0;
            GLsync fluidCounterFence = 0;
            bool hasPendingFluidCount = false;
        } gpuCache;

        Chunk() {
            allocateVoxels();
        }

        // Called when a chunk becomes active
        void allocateVoxels() {
            if (!voxelData) {
                voxelData = std::make_unique<Voxel[]>(size_t(DIM) * DIM * DIM);
            }
            resetVoxels();
        }

        // Called when a chunk is fully unloaded
        void releaseVoxels() {
            voxelData.reset();
        }

        // Clears all data
        void resetVoxels() {
            if (!voxelData) return;
            for (int x = 0; x < DIM; ++x) {
                for (int y = 0; y < DIM; ++y) {
                    for (int z = 0; z < DIM; ++z) {
                        Voxel& v = voxels(x, y, z);
                        v.type = 0;
                        v.material = 0;
                        v.density = -1000.0f;
                        v.fluidDensity = -1000.0f;
                        v.color = glm::vec3(0.0f);
                    }
                }
            }
        }

        void clear() {
            if (gpuCache.vao != 0) { glDeleteVertexArrays(1, &gpuCache.vao); gpuCache.vao = 0; }
            if (gpuCache.vbo != 0) { glDeleteBuffers(1, &gpuCache.vbo); gpuCache.vbo = 0; }
            if (gpuCache.triangleSSBO != 0) { glDeleteBuffers(1, &gpuCache.triangleSSBO); gpuCache.triangleSSBO = 0; }
            if (gpuCache.counterReadbackBuffer != 0) { glDeleteBuffers(1, &gpuCache.counterReadbackBuffer); gpuCache.counterReadbackBuffer = 0; }
            if (gpuCache.counterFence != 0) { glDeleteSync(gpuCache.counterFence); gpuCache.counterFence = 0; }
            if (gpuCache.fluidCounterReadbackBuffer != 0) { glDeleteBuffers(1, &gpuCache.fluidCounterReadbackBuffer); gpuCache.fluidCounterReadbackBuffer = 0; }
            if (gpuCache.fluidCounterFence != 0) { glDeleteSync(gpuCache.fluidCounterFence); gpuCache.fluidCounterFence = 0; }

            releaseVoxels();

            hasEmissive = false;
            hasFluid = false;
            inEmissiveList = false;
            gpuCache.vertexCount = 0;
            gpuCache.isValid = false;
            gpuCache.hasPendingCount = false;
            gpuCache.fluidVertexCount = 0;
            gpuCache.hasPendingFluidCount = false;
            gpuCache.nearbyLights.clear();
            emissiveLights.clear();
            meshDirty = true;
            lightingDirty = true;
            queuedForRebuild=false;

            lodOnlyDirty = false;
            lodSnapshotSlot = UINT32_MAX;
            lodFade = 1.0f;
        }

        void updateTypeFlags() {
            hasFluid = false;
            if (!voxelData) return;
            for (int x = 0; x < CHUNK_SIZE; ++x)
                for (int y = 0; y < CHUNK_SIZE; ++y)
                    for (int z = 0; z < CHUNK_SIZE; ++z)
                        if (voxels(x, y, z).type == 3) { hasFluid = true; return; }
        }
    };
}