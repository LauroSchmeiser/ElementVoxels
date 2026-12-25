#pragma once

#include <glm/glm.hpp>
#include <algorithm>
#include <cmath>
#include <vector>
#include "../rendering/VoxelStructures.h"
#include "../rendering/Chunk.h"
#include "../Game.h"

namespace gl3 {

    struct FastCraterCarver {
        static float squaredDistanceToAABB(const glm::vec3& p, const glm::vec3& bmin, const glm::vec3& bmax) {
            float dx = 0.0f;
            if      (p.x < bmin.x) dx = bmin.x - p.x;
            else if (p.x > bmax.x) dx = p.x - bmax.x;

            float dy = 0.0f;
            if      (p.y < bmin.y) dy = bmin.y - p.y;
            else if (p.y > bmax.y) dy = p.y - bmax.y;

            float dz = 0.0f;
            if      (p.z < bmin.z) dz = bmin.z - p.z;
            else if (p.z > bmax.z) dz = p.z - bmax.z;

            return dx*dx + dy*dy + dz*dz;
        }

        static int worldToChunk(float worldPos) {
            float chunkWorldSize = CHUNK_SIZE * VOXEL_SIZE;
            return (int)std::floor(worldPos / chunkWorldSize);
        }

        static glm::vec3 chunkMinWorld(const ChunkCoord& c) {
            return glm::vec3(c.x * CHUNK_SIZE * VOXEL_SIZE,
                             c.y * CHUNK_SIZE * VOXEL_SIZE,
                             c.z * CHUNK_SIZE * VOXEL_SIZE);
        }

        static void carveCrater(
                FixedGridChunkManager* mgr,
                const glm::vec3& center,
                float radius,
                float maxDepth,
                float densityThreshold,
                std::vector<ChunkCoord>* outTouchedChunks = nullptr,
                bool autoCreateChunks = false,
                uint32_t allowedTypeMask = 0xFFFFFFFFu
        ) {
            if (!mgr) return;
            if (radius <= 0.0f || maxDepth <= 0.0f) return;

            const float radiusSq = radius * radius;

            const int minCX = worldToChunk(center.x - radius);
            const int maxCX = worldToChunk(center.x + radius);
            const int minCY = worldToChunk(center.y - radius);
            const int maxCY = worldToChunk(center.y + radius);
            const int minCZ = worldToChunk(center.z - radius);
            const int maxCZ = worldToChunk(center.z + radius);

            for (int cx = minCX; cx <= maxCX; ++cx) {
                for (int cy = minCY; cy <= maxCY; ++cy) {
                    for (int cz = minCZ; cz <= maxCZ; ++cz) {
                        ChunkCoord cc{cx,cy,cz};

                        Chunk* chunk = mgr->getOrCreateChunk(cc);
                        if (!chunk || chunk->isCleared || !chunk->voxelData) {
                            continue;
                        }

                        const glm::vec3 cmin = chunkMinWorld(cc);
                        const glm::vec3 cmax = cmin + glm::vec3(CHUNK_SIZE * VOXEL_SIZE);

                        if (squaredDistanceToAABB(center, cmin, cmax) > radiusSq) {
                            continue;
                        }

                        glm::vec3 localCenterF = (center - cmin) / VOXEL_SIZE;
                        float rVox = radius / VOXEL_SIZE;

                        int minVx = std::max(0, (int)std::floor(localCenterF.x - rVox));
                        int maxVx = std::min(CHUNK_SIZE, (int)std::ceil (localCenterF.x + rVox));
                        int minVy = std::max(0, (int)std::floor(localCenterF.y - rVox));
                        int maxVy = std::min(CHUNK_SIZE, (int)std::ceil (localCenterF.y + rVox));
                        int minVz = std::max(0, (int)std::floor(localCenterF.z - rVox));
                        int maxVz = std::min(CHUNK_SIZE, (int)std::ceil (localCenterF.z + rVox));

                        bool touched = false;

                        for (int vx = minVx; vx <= maxVx; ++vx) {
                            float wx = cmin.x + vx * VOXEL_SIZE;
                            float dx = wx - center.x;
                            float dxSq = dx*dx;

                            for (int vy = minVy; vy <= maxVy; ++vy) {
                                float wy = cmin.y + vy * VOXEL_SIZE;
                                float dy = wy - center.y;
                                float dySq = dy*dy;

                                if (dxSq + dySq > radiusSq) continue;

                                for (int vz = minVz; vz <= maxVz; ++vz) {
                                    float wz = cmin.z + vz * VOXEL_SIZE;
                                    float dz = wz - center.z;

                                    float distSq = dxSq + dySq + dz*dz;
                                    if (distSq > radiusSq) continue;

                                    Voxel& v = chunk->voxels(vx,vy,vz);
                                    if (v.density < densityThreshold) continue;
                                    if (!(allowedTypeMask & (1u << v.type))) continue;

                                    float dist = std::sqrt(distSq);
                                    float t = dist / radius;
                                    float craterShape = (1.0f - t*t);
                                    float densityReduction = maxDepth * craterShape;

                                    float newDensity = v.density - densityReduction;

                                    if (v.density > 2.0f) newDensity = std::max(newDensity, 0.1f);

                                    v.density = newDensity;
                                    v.type = (newDensity < densityThreshold) ? 0 : v.type;

                                    touched = true;
                                }
                            }
                        }

                        if (touched) {
                            chunk->meshDirty = true;
                            chunk->lightingDirty = true;
                            chunk->updateTypeFlags();
                            if (outTouchedChunks) outTouchedChunks->push_back(cc);
                        }
                    }
                }
            }
        }
    };

    static void carveImpact(
            FixedGridChunkManager* mgr,
            const glm::vec3& surface,
            const glm::vec3& normal,
            float radius,
            float depth,
            std::vector<ChunkCoord>& touched)
    {
        if (!mgr || radius <= 0.0f || depth <= 0.0f) return;

        const float normalLength = glm::length(normal);
        if (normalLength < 1e-6f) return;

        const glm::vec3 n = normal / normalLength;
        const float verticalRadius = depth / 0.7f;
        const glm::vec3 center = surface + n * (0.3f * verticalRadius);
        const float band = VOXEL_SIZE * 1.5f;
        const float distanceScale = std::min(radius, verticalRadius);
        const float outerScale = 1.0f + band / distanceScale;
        const glm::vec3 normalSquared = n * n;

        const glm::vec3 extents = glm::sqrt(
                glm::max(
                        glm::vec3(0.0f),
                        radius * radius * (glm::vec3(1.0f) - normalSquared) +
                        verticalRadius * verticalRadius * normalSquared
                )
        ) * outerScale;

        const glm::vec3 lower =
                center - extents - glm::vec3(VOXEL_SIZE * 0.001f);
        const glm::vec3 upper = center + extents;

        for (int cx = worldToChunk(lower.x); cx <= worldToChunk(upper.x); ++cx) {
            for (int cy = worldToChunk(lower.y); cy <= worldToChunk(upper.y); ++cy) {
                for (int cz = worldToChunk(lower.z); cz <= worldToChunk(upper.z); ++cz) {
                    const ChunkCoord coord{cx, cy, cz};
                    Chunk* chunk = mgr->getChunk(coord);

                    if (!chunk || chunk->isCleared || !chunk->voxelData) continue;

                    const glm::vec3 chunkMin = FastCraterCarver::chunkMinWorld(coord);
                    const glm::vec3 localMin = (lower - chunkMin) / VOXEL_SIZE;
                    const glm::vec3 localMax = (upper - chunkMin) / VOXEL_SIZE;

                    const glm::ivec3 first = glm::max(
                            glm::ivec3(0),
                            glm::ivec3(glm::floor(localMin))
                    );

                    const glm::ivec3 last = glm::min(
                            glm::ivec3(CHUNK_SIZE),
                            glm::ivec3(glm::ceil(localMax))
                    );

                    bool changed = false;

                    for (int x = first.x; x <= last.x; ++x) {
                        for (int y = first.y; y <= last.y; ++y) {
                            for (int z = first.z; z <= last.z; ++z) {
                                Voxel& voxel = chunk->voxels(x, y, z);
                                if (voxel.type != 1u && voxel.type != 2u) continue;

                                const glm::vec3 offset =
                                        chunkMin + glm::vec3(x, y, z) * VOXEL_SIZE -
                                        center;

                                const float axial = glm::dot(offset, n);
                                const glm::vec3 radial = offset - axial * n;

                                const float q = std::sqrt(
                                        glm::dot(radial, radial) / (radius * radius) +
                                        axial * axial / (verticalRadius * verticalRadius)
                                );

                                const float cutDensity = (q - 1.0f) * distanceScale;

                                if (cutDensity >= band || cutDensity >= voxel.density) {
                                    continue;
                                }

                                voxel.density = cutDensity;
                                if (voxel.density < -0.5f) voxel.type = 0u;
                                changed = true;
                            }
                        }
                    }

                    if (changed) {
                        chunk->meshDirty = true;
                        chunk->lightingDirty = true;
                        touched.push_back(coord);
                    }
                }
            }
        }
    }
}