#pragma once

#include <chrono>
#include <vector>
#include <cmath>
#include <cstdint>
#include <functional>
#include <algorithm>
#include <stdexcept>

#include <glm/glm.hpp>
#include <glm/gtc/constants.hpp>

#include "../../../extern/robin_hood.h"
#include "../rendering/Chunk.h"
#include "../rendering/VoxelStructures.h"
#include "../rendering/FixedGridChunkManager.h"
#include "MaterialHardness.h"

#include <tracy/Tracy.hpp>
#define TRACY_CPU_ZONE(nameStr) ZoneScopedN(nameStr)


namespace gl3 {

    class VoxelCarver {
    public:
        struct CarveResult {
            std::vector<gl3::ChunkCoord> modifiedChunks;
            size_t voxelsModified = 0;
            float executionTimeMs = 0.0f;
        };

        struct VoxelUpdate {
            ChunkCoord coord;
            glm::ivec3 localPos;
            float newDensity;
            uint8_t newType;
            glm::vec3 color;
            uint64_t material;
        };

        struct CarveParams {
            float radius;
            float strength = 1.0f;
            uint8_t targetType = 1;
            glm::vec3 color{1.0f};
            uint64_t material = 0;
            bool autoCreate = true;
            bool additive = false;
            float densityThreshold = -0.5f;
            uint32_t allowedTypeMask = 0xFFFFFFFFu;
        };

        static CarveResult carveSDF(
                gl3::FixedGridChunkManager* chunkManager,
                const glm::vec3& center,
                const std::function<float(const glm::vec3&)>& sdf,
                const CarveParams& params
        ) {
            TRACY_CPU_ZONE("VoxelCarver::carveSDF");
            auto startTime = std::chrono::high_resolution_clock::now();

            CarveResult result;
            if (!chunkManager) return result;

            const int minCX = worldToChunk(center.x - params.radius);
            const int maxCX = worldToChunk(center.x + params.radius);
            const int minCY = worldToChunk(center.y - params.radius);
            const int maxCY = worldToChunk(center.y + params.radius);
            const int minCZ = worldToChunk(center.z - params.radius);
            const int maxCZ = worldToChunk(center.z + params.radius);

            std::vector<VoxelUpdate> pendingUpdates;
            pendingUpdates.reserve(estimateVoxelCount(params.radius));

            const float radiusSq = params.radius * params.radius;

            for (int cx = minCX; cx <= maxCX; ++cx) {
                for (int cy = minCY; cy <= maxCY; ++cy) {
                    for (int cz = minCZ; cz <= maxCZ; ++cz) {
                        ChunkCoord coord{cx, cy, cz};

                        glm::vec3 chunkMin = getChunkMin(coord);
                        glm::vec3 chunkMax = chunkMin + glm::vec3(CHUNK_SIZE * VOXEL_SIZE);

                        const float chunkDistSq = squaredDistanceToAABB(center, chunkMin, chunkMax);
                        if (chunkDistSq > radiusSq) continue;

                        Chunk* chunk = ensureChunkExists(chunkManager, coord, params.autoCreate);
                        if (!chunk) continue;

                        processChunkVoxelsSDF(
                                chunk, center, sdf, params,
                                chunkMin,
                                pendingUpdates,
                                result
                        );
                    }
                }
            }

            applyVoxelUpdates(chunkManager, pendingUpdates, result.modifiedChunks);

            auto endTime = std::chrono::high_resolution_clock::now();
            result.executionTimeMs =
                    std::chrono::duration<float, std::milli>(endTime - startTime).count();

            return result;
        }

        enum class SweptCarveStatus {
            Success,
            MissingChunks,
            UnknownAttackerMaterial,
            UnknownTargetMaterial,
            HardnessBlocked
        };

        struct SweptCarveResult {
            CarveResult carve;
            std::vector<ChunkCoord> missingChunks;
            SweptCarveStatus status = SweptCarveStatus::Success;
            uint32_t blockedMaterial = 0;
        };

        static SweptCarveResult carveSweptCapsule(
                FixedGridChunkManager* manager,
                const glm::vec3& start,
                const glm::vec3& end,
                float radius,
                uint32_t attackerMaterial,
                float hardnessBonus = 0.0f) {
            if (!manager) throw std::invalid_argument("Null chunk manager");

            auto finite = [](const glm::vec3& v) {
                return std::isfinite(v.x) &&
                       std::isfinite(v.y) &&
                       std::isfinite(v.z);
            };

            const glm::vec3 delta = end - start;
            const float lengthSquared = glm::dot(delta, delta);
            const float chunkSize = CHUNK_SIZE * VOXEL_SIZE;

            if (!finite(start) || !finite(end) || !std::isfinite(radius) ||
                radius <= 0.0f || radius > 4.0f * VOXEL_SIZE ||
                !std::isfinite(lengthSquared) ||
                lengthSquared > chunkSize * chunkSize) {
                throw std::invalid_argument("Invalid or oversized swept carve");
            }

            const float band = 1.5f * VOXEL_SIZE;
            const glm::vec3 lower =
                    glm::min(start, end) - glm::vec3(radius + band);
            const glm::vec3 upper =
                    glm::max(start, end) + glm::vec3(radius + band);

            const float limit =
                    (static_cast<float>(manager->radius()) + 1.0f) * chunkSize;

            if (!finite(lower) || !finite(upper) ||
                glm::any(glm::lessThan(lower, glm::vec3(-limit))) ||
                glm::any(glm::greaterThan(upper, glm::vec3(limit)))) {
                throw std::out_of_range("Swept carve outside chunk grid");
            }

            const glm::ivec3 first(
                    static_cast<int>(std::ceil(lower.x / chunkSize)) - 1,
                    static_cast<int>(std::ceil(lower.y / chunkSize)) - 1,
                    static_cast<int>(std::ceil(lower.z / chunkSize)) - 1);
            const glm::ivec3 last(
                    worldToChunk(upper.x),
                    worldToChunk(upper.y),
                    worldToChunk(upper.z));

            SweptCarveResult result;

            const auto attackerHardness = materialHardness(attackerMaterial);
            if (!attackerHardness) {
                result.status = SweptCarveStatus::UnknownAttackerMaterial;
                result.blockedMaterial = attackerMaterial;
                return result;
            }

            for (int x = first.x; x <= last.x; ++x)
                for (int y = first.y; y <= last.y; ++y)
                    for (int z = first.z; z <= last.z; ++z) {
                        const ChunkCoord coord{x, y, z};
                        const Chunk* chunk = manager->getChunk(coord);

                        if (!chunk || chunk->isCleared || !chunk->voxelData)
                            result.missingChunks.push_back(coord);
                    }

            if (!result.missingChunks.empty()) {
                result.status = SweptCarveStatus::MissingChunks;
                return result;
            }

            const auto begin = std::chrono::high_resolution_clock::now();

            for (int pass = 0; pass < 2; ++pass) {
            for (int cx = first.x; cx <= last.x; ++cx)
                for (int cy = first.y; cy <= last.y; ++cy)
                    for (int cz = first.z; cz <= last.z; ++cz) {
                        const ChunkCoord coord{cx, cy, cz};
                        Chunk* chunk = manager->getChunk(coord);
                        const glm::vec3 origin = getChunkMin(coord);

                        const glm::ivec3 minVoxel = glm::max(
                                glm::ivec3(0),
                                glm::ivec3(glm::ceil((lower - origin) / VOXEL_SIZE)));
                        const glm::ivec3 maxVoxel = glm::min(
                                glm::ivec3(CHUNK_SIZE),
                                glm::ivec3(glm::floor((upper - origin) / VOXEL_SIZE)));

                        bool changed = false;

                        for (int x = minVoxel.x; x <= maxVoxel.x; ++x)
                            for (int y = minVoxel.y; y <= maxVoxel.y; ++y)
                                for (int z = minVoxel.z; z <= maxVoxel.z; ++z) {
                                    Voxel& voxel = chunk->voxels(x, y, z);
                                    if (voxel.type != 1u && voxel.type != 2u) continue;

                                    const glm::vec3 point =
                                            origin + glm::vec3(x, y, z) * VOXEL_SIZE;
                                    const float t = lengthSquared > 1e-12f
                                                    ? glm::clamp(
                                                    glm::dot(point - start, delta) /
                                                    lengthSquared,
                                                    0.0f, 1.0f)
                                                    : 0.0f;

                                    const float cutDensity =
                                            glm::length(point - (start + t * delta)) -
                                            radius;

                                    if (cutDensity >= band ||
                                        cutDensity >= voxel.density) continue;

                                    if (pass == 0) {
                                        // Only voxels actually removed can block the cut.
                                        if (cutDensity >= 0.0f) continue;

                                        const auto targetHardness =
                                                materialHardness(voxel.material);

                                        if (!targetHardness) {
                                            result.status =
                                                    SweptCarveStatus::UnknownTargetMaterial;
                                            result.blockedMaterial = voxel.material;
                                            return result;
                                        }

                                        if (*attackerHardness + hardnessBonus <= *targetHardness) {
                                            result.status =
                                                    SweptCarveStatus::HardnessBlocked;
                                            result.blockedMaterial = voxel.material;
                                            return result;
                                        }

                                        continue;
                                    }

                                    voxel.density = cutDensity;
                                    if (voxel.density < -0.5f) voxel.type = 0u;

                                    changed = true;
                                    ++result.carve.voxelsModified;
                                }

                        if (changed) {
                            chunk->meshDirty = true;
                            chunk->lightingDirty = true;
                            chunk->updateTypeFlags();
                            result.carve.modifiedChunks.push_back(coord);
                        }
                    }
            }

            result.carve.executionTimeMs =
                    std::chrono::duration<float, std::milli>(
                            std::chrono::high_resolution_clock::now() - begin).count();
            return result;
        }

    private:

        static int worldToChunk(float worldPos) {
            const float chunkWorldSize = CHUNK_SIZE * gl3::VOXEL_SIZE;
            return (int)std::floor(worldPos / chunkWorldSize);
        }

        static glm::vec3 getChunkMin(const ChunkCoord& coord) {
            return glm::vec3(
                    coord.x * CHUNK_SIZE * gl3::VOXEL_SIZE,
                    coord.y * CHUNK_SIZE * gl3::VOXEL_SIZE,
                    coord.z * CHUNK_SIZE * gl3::VOXEL_SIZE
            );
        }

        static float squaredDistanceToAABB(const glm::vec3& point,
                                           const glm::vec3& bmin,
                                           const glm::vec3& bmax) {
            const float dx = glm::max(bmin.x - point.x,  point.x - bmax.x);
            const float dy = glm::max(bmin.y - point.y,  point.y - bmax.y);
            const float dz = glm::max(bmin.z - point.z, point.z - bmax.z);
            return dx * dx + dy * dy + dz * dz;
        }

        static size_t estimateVoxelCount(float radius) {
            const float sphereVolume = (4.0f / 3.0f) * glm::pi<float>() * radius * radius * radius;
            const float voxelVolume = VOXEL_SIZE * VOXEL_SIZE * VOXEL_SIZE;
            return (size_t)(sphereVolume / voxelVolume * 1.5f);
        }

        static void processChunkVoxelsSDF(
                Chunk* chunk,
                const glm::vec3& center,
                const std::function<float(const glm::vec3&)>& sdf,
                const CarveParams& params,
                const glm::vec3& chunkMin,
                std::vector<VoxelUpdate>& updates,
                CarveResult& result
        ) {
            TRACY_CPU_ZONE("VoxelCarver::processChunkVoxelsSDF");
            const float voxelSize = VOXEL_SIZE;
            const float radiusSq = params.radius * params.radius;

            const glm::vec3 localCenter = (center - chunkMin) / voxelSize;
            const float radiusVox = params.radius / voxelSize;

            const int minVx = glm::max(0, (int)std::floor(localCenter.x - radiusVox));
            const int maxVx = glm::min(CHUNK_SIZE, (int)std::ceil(localCenter.x + radiusVox));
            const int minVy = glm::max(0, (int)std::floor(localCenter.y - radiusVox));
            const int maxVy = glm::min(CHUNK_SIZE, (int)std::ceil(localCenter.y + radiusVox));
            const int minVz = glm::max(0, (int)std::floor(localCenter.z - radiusVox));
            const int maxVz = glm::min(CHUNK_SIZE, (int)std::ceil(localCenter.z + radiusVox));

            for (int vx = minVx; vx <= maxVx; ++vx) {
                const float worldX = chunkMin.x + vx * voxelSize;
                const float dx = worldX - center.x;
                const float dxSq = dx * dx;

                for (int vy = minVy; vy <= maxVy; ++vy) {
                    const float worldY = chunkMin.y + vy * voxelSize;
                    const float dy = worldY - center.y;
                    const float dySq = dy * dy;

                    if (dxSq + dySq > radiusSq) continue;

                    for (int vz = minVz; vz <= maxVz; ++vz) {
                        const float worldZ = chunkMin.z + vz * voxelSize;
                        const float dz = worldZ - center.z;

                        const float distSq = dxSq + dySq + dz * dz;
                        if (distSq > radiusSq) continue;

                        Voxel& voxel = chunk->voxels(vx,vy,vz);

                        if (!params.additive && voxel.density < params.densityThreshold) {
                            continue;
                        }
                        if (!(params.allowedTypeMask & (1u << voxel.type))) {
                            continue;
                        }

                        const glm::vec3 worldPos(worldX, worldY, worldZ);
                        const float sdfValue = sdf(worldPos);

                        float newDensity = voxel.density;
                        if (params.additive) {
                            newDensity = glm::max(voxel.density, sdfValue * params.strength);
                        } else {
                            newDensity = voxel.density + (sdfValue * params.strength);
                        }

                        const uint8_t newType = (newDensity < params.densityThreshold) ? 0 : params.targetType;

                        const bool densityChanged =
                                std::abs(newDensity - voxel.density) > 0.001f;

                        const bool typeChanged =
                                voxel.type != newType;

                        const bool materialChanged =
                                voxel.material != params.material;

                        const bool colorChanged =
                                voxel.color != params.color;

                        if (densityChanged || typeChanged || materialChanged || colorChanged) {
                            updates.push_back(VoxelUpdate{
                                    chunk->coord,
                                    glm::ivec3(vx, vy, vz),
                                    newDensity,
                                    newType,
                                    params.color,
                                    params.material
                            });
                            result.voxelsModified++;
                        }
                    }
                }
            }
        }

        static void applyVoxelUpdates(
                FixedGridChunkManager* chunkManager,
                const std::vector<VoxelUpdate>& updates,
                std::vector<ChunkCoord>& modifiedChunks
        ) {
            TRACY_CPU_ZONE("VoxelCarver::applyVoxelUpdates");
            if (!chunkManager) return;

            robin_hood::unordered_flat_map<ChunkCoord, bool, ChunkCoordHash> chunkDirty;
            chunkDirty.reserve(updates.size() / 64 + 16);

            for (const auto& update : updates) {
                Chunk* chunk = chunkManager->getOrCreateChunk(update.coord);
                if (!chunk) continue;

                Voxel& voxel = chunk->voxels(update.localPos.x,update.localPos.y,update.localPos.z);
                voxel.density = update.newDensity;
                voxel.type = update.newType;
                voxel.color = update.color;
                voxel.material = update.material;

                auto it = chunkDirty.find(update.coord);
                if (it == chunkDirty.end()) {
                    chunkDirty[update.coord] = true;
                    chunk->meshDirty = true;
                    chunk->lightingDirty = true;

                    chunk->updateTypeFlags();

                    modifiedChunks.push_back(update.coord);
                }
            }
        }

        static Chunk* ensureChunkExists(
                FixedGridChunkManager* chunkManager,
                const ChunkCoord& coord,
                bool autoCreate
        ) {
            Chunk* chunk = chunkManager->getOrCreateChunk(coord);
            if (!chunk) return nullptr;
            return chunk;
        }
    };

}