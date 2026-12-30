#pragma once
#include "Chunk.h"
#include "VoxelStructures.h"
#include "marchingTables.h"
#include "GpuStructsStd430.h"
#include "Shader.h"
#include "../../../extern/robin_hood.h"
#include "SunBillboard.h"
#include <iostream>
#include <future>
#include <vector>

namespace gl3 {
    class FixedGridChunkManager;
    class ChunkRenderer {

        FixedGridChunkManager* chunkManager = nullptr;
        std::unique_ptr<Shader> marchingCubesShader;
        std::unique_ptr<Shader> commitChunkMeshShader;

        const int DIM = CHUNK_SIZE+2; //Chunk Size with a bit off padding for marching cubes
        size_t voxelCount = DIM * DIM * DIM; //How many voxels can be in one Chunk

        GLuint ssboEdgeTable = 0, ssboTriTable = 0,
                ssboCounter = 0;

        GLuint globalChunkVertexBuffer = 0;

        size_t vertLimit = 2500;

        // Counter SSBO layout: [0] emitted vertices (capped), [1] requested vertices (uncapped).
        static constexpr size_t COUNTER_BYTES = 2 * sizeof(uint32_t);

        GLuint scratchVertexBuffer = 0;
        uint32_t scratchMaxVerts = 0;
        void commitScratchMesh(Chunk* chunk, bool fluid, bool keepOnOverflow);

        struct OverflowJob {
            enum class State { WaitingGpu, Simplifying };
            Chunk* chunk = nullptr;
            bool fluid = false;
            uint32_t slot = 0;
            uint32_t version = 0;
            State state = State::WaitingGpu;
            GLuint readback = 0;
            GLsync fence = nullptr;
            bool mapped = false;
            std::future<std::vector<OutVertexStd430>> result;
        };
        static constexpr size_t MAX_OVERFLOW_JOBS = 2;
        static constexpr GLintptr OVERFLOW_READBACK_VERTEX_OFFSET = 16;
        std::vector<OverflowJob> overflowJobs;
        std::vector<GLuint> freeOverflowReadbacks;

        bool startOverflowJob(Chunk* chunk, bool fluid);
        void pollOverflowJobs();
        void applyOverflowResult(const OverflowJob& job, const std::vector<OutVertexStd430>& verts);

        struct VoxelUploadSlot {
            GLuint buffer = 0;
            GLsync fence = nullptr;
        };

        static constexpr size_t VOXEL_UPLOAD_RING_SIZE = 8;
        std::array<VoxelUploadSlot, VOXEL_UPLOAD_RING_SIZE> voxelUploadRing{};
        size_t nextVoxelUploadSlot = 0;

        float lodStep;
        static constexpr uint32_t LOD_SNAPSHOT_COUNT = 64;
        Chunk* lodSnapshotOwners[LOD_SNAPSHOT_COUNT]{};
        uint32_t lodSnapshotSourceSlots[LOD_SNAPSHOT_COUNT]{};

        void releaseLodSnapshot(Chunk* chunk);
        bool captureLodSnapshot(Chunk* chunk);

        void setupSSBOsAndTables();
        bool tryResolveChunkVertexCount(Chunk* chunk);
        VoxelUploadSlot* tryAcquireVoxelUploadSlot();
        void uploadVoxelChunk(const Chunk &chunk, const glm::vec3 *overrideColor);
        void resetAtomicCounter();
        void setComputeUniforms(const glm::vec3& chunkOrigin, Shader& computeShader);
        void setupChunkBatchBuffers(int maxChunksGpu);
        void ensureCounterReadbackBuffer(Chunk *chunk);

        void ensureFluidCounterReadbackBuffer(Chunk* chunk);
        bool tryResolveFluidVertexCount(Chunk* chunk);

    public:
        int MAX_CHUNKS_GPU = 3000;

        void generateChunkMesh(Chunk* chunk, int lodStep = 1);
        bool requestChunkMesh(Chunk* chunk, int lod);
        void updateLodTransitions(float dt);
        static int lodToStep(int lod) { return 1 << lod; }

        void clearLightCaches();

        ChunkRenderer(FixedGridChunkManager* chunkMgr);
        ~ChunkRenderer();

        void initialize();

        GLuint globalChunkVAO = 0;
        GLuint chunkIndirectBuffer = 0;
        const int LIGHT_UPDATE_INTERVAL=301;
        std::vector<gl3::VoxelLight> mergedEmissiveLightPool;
        void buildAndUploadChunkLightIndexBuffer(int camCX, int camCY, int camCZ, int renderRadius);


        void updateChunkLights(Chunk *chunk);

        uint32_t lightIndexFromPtr(const VoxelLight *ptr) const;
        const int MAX_LIGHTS = 4; // has to match marching cubes shader
        const float LIGHT_RADIUS = 300.0f * CHUNK_SIZE*VOXEL_SIZE*2;
        uint64_t frameCounter = 180;
        const float LIGHT_RADIUS_SQ = LIGHT_RADIUS * LIGHT_RADIUS;
        std::vector<const gl3::VoxelLight *> flatEmissiveLightList;

        robin_hood::unordered_map<ChunkCoord, std::vector<VoxelLight *>, ChunkCoordHash> lightSpatialHash;


        void updateLightSpatialHash();

        void uploadMergedLightsToGPU();

        void collectEmissiveBillboards(std::vector<SunInstance>& out, robin_hood::unordered_set<uint32_t>& usedIds,Chunk* chunk);
        void collectMergedEmissiveBillboards(std::vector<SunInstance>& out);

        GLuint ssboLights = 0;
        size_t mergedLightCapacity = 1024;
        GLuint ssboChunkLightIdx = 0;

        void setupLightSSBOs();

        void setupFluidBatchBuffers(int maxChunksGpu);
        void generateFluidMesh(Chunk* chunk, int lodStep, bool hadSolidMesh = true);
        size_t FLUID_CHUNK_MAX_VERTS=0;
        std::unique_ptr<Shader> fluidMarchingCubesShader;
        GLuint globalFluidVertexBuffer = 0;
        GLuint fluidIndirectBuffer = 0;
        GLuint globalFluidVAO = 0;

        GLuint ssboVoxels = 0;

        std::vector<Chunk*> pendingCountChunks;

        void resolvePendingVertexCounts();

        void resolvePendingFluidVertexCounts();
        std::vector<Chunk*> pendingFluidCountChunks;

        size_t CHUNK_MAX_VERTS = 0;

        bool tryRebuildChunkMeshes(Chunk *chunk, int lod);

        static std::vector<OutVertexStd430> simplifyTriangleSoup(const OutVertexStd430 *soup, size_t n, size_t maxVerts);
    };

}