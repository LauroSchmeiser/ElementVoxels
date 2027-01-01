#include "VoxelPhysicsManager.h"
#include "soloud.h"
#include "../Sounds/SoundManager.h"
#include <glm/gtc/quaternion.hpp>
#include <glm/gtc/constants.hpp>
#include <algorithm>
#include <cmath>

#include <tracy/Tracy.hpp>
#define TRACY_CPU_ZONE(nameStr) ZoneScopedN(nameStr)

namespace gl3 {

    // Records a hit for the trigger system. Called before the bounce changes the velocity.
    template <typename ChunkManager>
    static void registerContact(ChunkManager* chunks, VoxelPhysicsBody& body,
                                const glm::vec3& point, const glm::vec3& normal, bool world) {
        if (!body.payload || body.contactCooldown > 0.0f) return;
        if (world && -glm::dot(body.velocity, normal) < VOXEL_SIZE) return;   // rolling, not hitting

        body.contactCooldown = 0.15f;
        body.contactPending = true;
        ++body.contactCount;
        body.contactPoint = point;
        body.contactNormal = normal;
        body.contactVelocity = body.velocity;
        body.contactMaterial = 0xFFFFFFFFu;
        if (!world || !chunks) return;

        // Material of the densest solid voxel corner just inside the surface
        const glm::vec3 inside = point - normal * (0.5f * VOXEL_SIZE);
        const float chunkSize = CHUNK_SIZE * VOXEL_SIZE;
        const glm::vec3 base = glm::floor(inside / VOXEL_SIZE) * VOXEL_SIZE;
        float best = 0.0f;
        for (int i = 0; i < 8; ++i) {
            const glm::vec3 c = base + glm::vec3(i & 1, (i >> 1) & 1, (i >> 2) & 1) * VOXEL_SIZE;
            const glm::ivec3 cc(glm::floor(c / chunkSize));
            auto* chunk = chunks->getChunk(ChunkCoord{cc.x, cc.y, cc.z});
            if (!chunk || chunk->isCleared || !chunk->voxelData) continue;
            const glm::ivec3 l = glm::clamp(glm::ivec3(glm::round((c - glm::vec3(cc) * chunkSize) / VOXEL_SIZE)),
                                            glm::ivec3(0), glm::ivec3(CHUNK_SIZE));
            const Voxel& voxel = chunk->voxels(l.x, l.y, l.z);
            if (voxel.density >= best) {
                best = voxel.density;
                body.contactMaterial = voxel.material;
            }
        }
    }

    VoxelPhysicsBody* VoxelPhysicsManager::createBody(
            const glm::vec3& position,
            float mass,
            VoxelPhysicsBody::ShapeType shape,
            const glm::vec3& extents
    ) {
        static uint64_t nextId = 1;

        auto body = std::make_unique<VoxelPhysicsBody>();
        body->id = nextId++;
        body->position = position;
        body->prevPosition = position;
        body->velocity = glm::vec3(0.0f);
        body->angularVelocity = glm::vec3(0.0f);
        body->mass = mass;
        body->shapeType = shape;
        body->shapeExtents = extents;
        body->orientation = glm::quat(1,0,0,0);

        switch(shape) {
            case VoxelPhysicsBody::ShapeType::SPHERE: body->radius = extents.x; break;
            case VoxelPhysicsBody::ShapeType::BOX:    body->radius = glm::length(extents); break;
            default:                                  body->radius = glm::length(extents); break;
        }

        VoxelPhysicsBody* ptr = body.get();
        bodies.push_back(std::move(body));
        return ptr;
    }

    VoxelPhysicsBody* VoxelPhysicsManager::getBodyById(uint64_t id) const {
        for (auto& b : bodies) {
            if (b->id == id) return b.get();
        }
        return nullptr;
    }

    void VoxelPhysicsManager::removeBody(uint64_t id) {
        bodies.erase(
                std::remove_if(bodies.begin(), bodies.end(),
                               [id](const std::unique_ptr<VoxelPhysicsBody>& b){ return b->id == id; }),
                bodies.end()
        );
    }

    float VoxelPhysicsManager::sampleDensity(const glm::vec3& worldPos) {
        if (!chunkManager) return -10000.0f;

        const float chunkWorldSize = CHUNK_SIZE * VOXEL_SIZE;
        int cx = static_cast<int>(std::floor(worldPos.x / chunkWorldSize));
        int cy = static_cast<int>(std::floor(worldPos.y / chunkWorldSize));
        int cz = static_cast<int>(std::floor(worldPos.z / chunkWorldSize));

        ChunkCoord coord{cx, cy, cz};
        Chunk* chunk = chunkManager->getChunk(coord);
        if (!chunk || chunk->isCleared || !chunk->voxelData) {
            return -1000.0f;
        }

        glm::vec3 chunkMin(cx * chunkWorldSize, cy * chunkWorldSize, cz * chunkWorldSize);
        glm::vec3 local = (worldPos - chunkMin) / VOXEL_SIZE;

        // Trilinear interpolation
        int ix = static_cast<int>(std::floor(local.x));
        int iy = static_cast<int>(std::floor(local.y));
        int iz = static_cast<int>(std::floor(local.z));

        ix = glm::clamp(ix, 0, CHUNK_SIZE - 1);
        iy = glm::clamp(iy, 0, CHUNK_SIZE - 1);
        iz = glm::clamp(iz, 0, CHUNK_SIZE - 1);

        float fx = local.x - ix;
        float fy = local.y - iy;
        float fz = local.z - iz;

        fx = glm::clamp(fx, 0.0f, 1.0f);
        fy = glm::clamp(fy, 0.0f, 1.0f);
        fz = glm::clamp(fz, 0.0f, 1.0f);

        int ix1 = glm::min(ix + 1, CHUNK_SIZE);
        int iy1 = glm::min(iy + 1, CHUNK_SIZE);
        int iz1 = glm::min(iz + 1, CHUNK_SIZE);

        // Sample 8 corners
        float s000 = chunk->voxels(ix,iy,iz).density;
        float s100 = chunk->voxels(ix1,iy,iz).density;
        float s010 = chunk->voxels(ix,iy,iz).density;
        float s110 = chunk->voxels(ix1,iy1,iz).density;
        float s001 = chunk->voxels(ix,iy,iz1).density;
        float s101 = chunk->voxels(ix1,iy,iz1).density;
        float s011 = chunk->voxels(ix,iy1,iz1).density;
        float s111 = chunk->voxels(ix1,iy1,iz1).density;

        // Trilinear interpolation
        auto lerp = [](float a, float b, float t) { return a + (b - a) * t; };

        float c00 = lerp(s000, s100, fx);
        float c10 = lerp(s010, s110, fx);
        float c01 = lerp(s001, s101, fx);
        float c11 = lerp(s011, s111, fx);

        float c0 = lerp(c00, c10, fy);
        float c1 = lerp(c01, c11, fy);

        return lerp(c0, c1, fz);
    }


    glm::vec3 VoxelPhysicsManager::sampleGradient(const glm::vec3& worldPos) {
        const float e = VOXEL_SIZE * 0.5f;

        float dx = sampleDensityTrilinear(worldPos + glm::vec3(e, 0, 0)) -
                sampleDensityTrilinear(worldPos - glm::vec3(e, 0, 0));
        float dy = sampleDensityTrilinear(worldPos + glm::vec3(0, e, 0)) -
                sampleDensityTrilinear(worldPos - glm::vec3(0, e, 0));
        float dz = sampleDensityTrilinear(worldPos + glm::vec3(0, 0, e)) -
                sampleDensityTrilinear(worldPos - glm::vec3(0, 0, e));

        return glm::vec3(dx, dy, dz);
    }


    bool VoxelPhysicsManager::checkBoxCollision(
            const VoxelPhysicsBody& body,
            glm::vec3& outNormal,
            float& outPenetration
    ) {
        glm::vec3 halfExtents = body.shapeExtents;
        glm::mat3 rot = glm::mat3_cast(body.orientation);

        glm::vec3 corners[8];
        for (int i = 0; i < 8; ++i) {
            glm::vec3 localCorner(
                    (i & 1) ? halfExtents.x : -halfExtents.x,
                    (i & 2) ? halfExtents.y : -halfExtents.y,
                    (i & 4) ? halfExtents.z : -halfExtents.z
            );
            corners[i] = body.position + rot * localCorner;
        }

        float maxPenetration = 0.0f;
        glm::vec3 collisionNormal(0.0f);
        int collisionCount = 0;

        for (int i = 0; i < 8; ++i) {
            float density = sampleDensityTrilinear(corners[i]);

            if (density > 0) {
                float penetration = density;
                glm::vec3 normal = sampleNormal(corners[i]);

                collisionNormal += normal;
                maxPenetration = std::max(maxPenetration, penetration);
                collisionCount++;
            }
        }

        const int edges[12][2] = {
                {0,1}, {1,3}, {3,2}, {2,0},
                {4,5}, {5,7}, {7,6}, {6,4},
                {0,4}, {1,5}, {3,7}, {2,6}
        };

        for (int e = 0; e < 12; ++e) {
            glm::vec3 edgeCenter = (corners[edges[e][0]] + corners[edges[e][1]]) * 0.5f;
            float density = sampleDensityTrilinear(edgeCenter);

            if (density > 0) {
                float penetration = density;
                glm::vec3 normal = sampleNormal(edgeCenter);

                collisionNormal += normal;
                maxPenetration = std::max(maxPenetration, penetration);
                collisionCount++;
            }
        }

        if (collisionCount > 0) {
            outNormal = glm::normalize(collisionNormal);
            outPenetration = maxPenetration;
            return true;
        }

        return false;
    }


    float VoxelPhysicsManager::getDensityAtWorldCorner(const glm::vec3& worldPos) {
        if (!chunkManager) return -10000.0f;

        int gx = (int)std::floor(worldPos.x / VOXEL_SIZE);
        int gy = (int)std::floor(worldPos.y / VOXEL_SIZE);
        int gz = (int)std::floor(worldPos.z / VOXEL_SIZE);

        auto floordiv = [](int a, int b) {
            int q = a / b;
            int r = a % b;
            if (r != 0 && ((r > 0) != (b > 0))) --q;
            return q;
        };

        int cx = floordiv(gx, CHUNK_SIZE);
        int cy = floordiv(gy, CHUNK_SIZE);
        int cz = floordiv(gz, CHUNK_SIZE);

        int lx = gx - cx * CHUNK_SIZE;
        int ly = gy - cy * CHUNK_SIZE;
        int lz = gz - cz * CHUNK_SIZE;

        lx = glm::clamp(lx, 0, CHUNK_SIZE);
        ly = glm::clamp(ly, 0, CHUNK_SIZE);
        lz = glm::clamp(lz, 0, CHUNK_SIZE);

        Chunk* chunk = chunkManager->getChunk(ChunkCoord{cx, cy, cz});
        if (!chunk || chunk->isCleared || !chunk->voxelData) {
            return -1000.0f;
        }

        return chunk->voxels(lx,ly,lz).density;
    }

    float VoxelPhysicsManager::sampleDensityTrilinear(const glm::vec3& worldPos) {
        if (!chunkManager) return -10000.0f;

        const float chunkWorldSize = CHUNK_SIZE * VOXEL_SIZE;
        int baseCX = static_cast<int>(std::floor(worldPos.x / chunkWorldSize));
        int baseCY = static_cast<int>(std::floor(worldPos.y / chunkWorldSize));
        int baseCZ = static_cast<int>(std::floor(worldPos.z / chunkWorldSize));

        ChunkCoord baseCoord{baseCX, baseCY, baseCZ};
        glm::vec3 chunkMin = glm::vec3(baseCoord.x * chunkWorldSize,
                                       baseCoord.y * chunkWorldSize,
                                       baseCoord.z * chunkWorldSize);

        glm::vec3 local = (worldPos - chunkMin) / VOXEL_SIZE;

        float fx = local.x - std::floor(local.x);
        float fy = local.y - std::floor(local.y);
        float fz = local.z - std::floor(local.z);

        int ix = static_cast<int>(std::floor(local.x));
        int iy = static_cast<int>(std::floor(local.y));
        int iz = static_cast<int>(std::floor(local.z));

        float samples[2][2][2];
        for (int dx = 0; dx <= 1; ++dx) {
            for (int dy = 0; dy <= 1; ++dy) {
                for (int dz = 0; dz <= 1; ++dz) {
                    glm::vec3 cornerWorld =
                            chunkMin + glm::vec3((float)(ix + dx), (float)(iy + dy), (float)(iz + dz)) * VOXEL_SIZE;
                    samples[dx][dy][dz] = getDensityAtWorldCorner(cornerWorld);
                }
            }
        }

        auto lerp = [](float a, float b, float t) { return a + (b - a) * t; };

        float c00 = lerp(samples[0][0][0], samples[1][0][0], fx);
        float c10 = lerp(samples[0][1][0], samples[1][1][0], fx);
        float c01 = lerp(samples[0][0][1], samples[1][0][1], fx);
        float c11 = lerp(samples[0][1][1], samples[1][1][1], fx);

        float c0 = lerp(c00, c10, fy);
        float c1 = lerp(c01, c11, fy);

        return lerp(c0, c1, fz);
    }

    float VoxelPhysicsManager::solidFractionAround(const glm::vec3& p, float radius) {
        constexpr int n = 2;
        int solid = 0;
        int total = 0;
        for (int x = -n; x <= n; ++x)
            for (int y = -n; y <= n; ++y)
                for (int z = -n; z <= n; ++z) {
                    const glm::vec3 q = p + glm::vec3(x, y, z) * (radius / n);
                    ++total;
                    if (sampleDensityTrilinear(q) > 0.0f) ++solid;
                }
        return total > 0 ? static_cast<float>(solid) / static_cast<float>(total) : 0.0f;
    }


    bool VoxelPhysicsManager::checkVoxelCollision(
            VoxelPhysicsBody& body,
            glm::vec3& outNormal,
            float& outPenetration
    ) {
        if (body.shapeType == VoxelPhysicsBody::ShapeType::SPHERE) {
            const int numSamples = 26;

            glm::vec3 sampleDirs[26];
            int idx = 0;

            sampleDirs[idx++] = glm::vec3(1, 0, 0);
            sampleDirs[idx++] = glm::vec3(-1, 0, 0);
            sampleDirs[idx++] = glm::vec3(0, 1, 0);
            sampleDirs[idx++] = glm::vec3(0, -1, 0);
            sampleDirs[idx++] = glm::vec3(0, 0, 1);
            sampleDirs[idx++] = glm::vec3(0, 0, -1);

            sampleDirs[idx++] = glm::normalize(glm::vec3(1, 1, 0));
            sampleDirs[idx++] = glm::normalize(glm::vec3(1, -1, 0));
            sampleDirs[idx++] = glm::normalize(glm::vec3(-1, 1, 0));
            sampleDirs[idx++] = glm::normalize(glm::vec3(-1, -1, 0));
            sampleDirs[idx++] = glm::normalize(glm::vec3(1, 0, 1));
            sampleDirs[idx++] = glm::normalize(glm::vec3(1, 0, -1));
            sampleDirs[idx++] = glm::normalize(glm::vec3(-1, 0, 1));
            sampleDirs[idx++] = glm::normalize(glm::vec3(-1, 0, -1));
            sampleDirs[idx++] = glm::normalize(glm::vec3(0, 1, 1));
            sampleDirs[idx++] = glm::normalize(glm::vec3(0, 1, -1));
            sampleDirs[idx++] = glm::normalize(glm::vec3(0, -1, 1));
            sampleDirs[idx++] = glm::normalize(glm::vec3(0, -1, -1));

            sampleDirs[idx++] = glm::normalize(glm::vec3(1, 1, 1));
            sampleDirs[idx++] = glm::normalize(glm::vec3(1, 1, -1));
            sampleDirs[idx++] = glm::normalize(glm::vec3(1, -1, 1));
            sampleDirs[idx++] = glm::normalize(glm::vec3(1, -1, -1));
            sampleDirs[idx++] = glm::normalize(glm::vec3(-1, 1, 1));
            sampleDirs[idx++] = glm::normalize(glm::vec3(-1, 1, -1));
            sampleDirs[idx++] = glm::normalize(glm::vec3(-1, -1, 1));
            sampleDirs[idx++] = glm::normalize(glm::vec3(-1, -1, -1));

            float maxPenetration = -std::numeric_limits<float>::infinity();
            glm::vec3 bestNormal(0, 1, 0);
            glm::vec3 bestSamplePos = body.position;
            bool hit = false;

            for (int i = 0; i < numSamples; ++i) {
                glm::vec3 samplePos = body.position + sampleDirs[i] * body.radius;
                float density = sampleDensityTrilinear(samplePos);

                if (density > 0.0f) {
                    hit = true;

                    float signedDist = density - body.radius;

                    if (signedDist > maxPenetration) {
                        maxPenetration = signedDist;
                        bestSamplePos = samplePos;
                        bestNormal = sampleNormal(samplePos);
                    }
                }
            }

            const float skinWidth = 0.02f * VOXEL_SIZE;
            if (!hit || maxPenetration <= skinWidth) {
                return false;
            }

            outNormal = glm::normalize(bestNormal);
            outPenetration = maxPenetration;

            return true;
        }

        if (body.shapeType == VoxelPhysicsBody::ShapeType::BOX) {
            return checkBoxCollision(body, outNormal, outPenetration);
        }

        return false;
    }

    void VoxelPhysicsManager::resolveCollision(
            VoxelPhysicsBody& body,
            const glm::vec3& normal,
            float penetration,
            float impactSpeed
    ) {
        const float extraMargin = 0.01f * VOXEL_SIZE;
        body.position += normal * (penetration + extraMargin);
        float velDotNormal = glm::dot(body.velocity, normal);

        if (velDotNormal < 0) {
            glm::vec3 normalVel = normal * velDotNormal;
            glm::vec3 tangentVel = body.velocity - normalVel;

            glm::vec3 newNormalVel = -normalVel * body.restitution;

            glm::vec3 newTangentVel = tangentVel * (1.0f - body.friction);

            body.velocity = newNormalVel + newTangentVel;

            if (glm::length(tangentVel) > 0.1f) {
                glm::vec3 rotationAxis = glm::cross(normal, tangentVel);
                float rotSpeed = glm::length(tangentVel) * body.friction * 0.5f / glm::max(body.radius, 0.1f);
                body.angularVelocity += glm::normalize(rotationAxis) * rotSpeed;
            }
        }

        body.angularVelocity *= 0.85f;
    }

    void VoxelPhysicsManager::update(float dt, std::vector<uint64_t>& removedBodies) {
        removedBodies.clear();

        // integrate + voxel collisions + lifetime
        size_t i = 0;
        while (i < bodies.size()) {
            bool removedCurrentBody = false;

            VoxelPhysicsBody* body = bodies[i].get();

            // Lifetime check
            if (body->lifetime > 0.0f) {
                body->lifetime -= dt;
                if (body->lifetime <= 0.0f) {
                    removedBodies.push_back(body->id);

                    bodies[i] = std::move(bodies.back());
                    bodies.pop_back();
                    continue;
                }
            }

            if (!body->active) {
                ++i;
                continue;
            }

            if (body->isAnchor) {   // never moves, never touches terrain
                body->contactCooldown = glm::max(0.0f, body->contactCooldown - dt);
                ++i;
                continue;
            }

            if (body->stuck) {
                body->orbitActive = false;
                body->velocity = glm::vec3(0.0f);
                body->angularVelocity = glm::vec3(0.0f);

                if (body->stuckToBodyId != 0) {
                    if (VoxelPhysicsBody* host = getBodyById(body->stuckToBodyId)) {
                        body->position = host->position + body->stuckOffset;
                    } else {
                        body->stuck = false;
                        body->stuckToBodyId = 0;
                        body->stuckOffset = glm::vec3(0.0f);
                    }
                }

                ++i;
                continue;
            }

            body->impactVfxCooldown = glm::max(0.0f, body->impactVfxCooldown - dt);
            body->groupCollisionGrace = glm::max(0.0f, body->groupCollisionGrace - dt);
            body->contactCooldown = glm::max(0.0f, body->contactCooldown - dt);

            bool wasInFluid=body->inFluid;
            float fluid = sampleFluidDensityTrilinear(body->position);
            body->inFluid = fluid >= 0.0f;
            if(!wasInFluid&&body->inFluid)
            {
                SoLoud::handle h = g_SoundManager.playSound3D(
                    SoundID::WaterSplash,
                    body->position,
                    1.0f,
                    1.0f
            );
            }

            if (body->orbitActive && dt > 0.0f) {
                constexpr float angularSpeed = 0.8f;
                const float angle = angularSpeed * dt;
                const float c = std::cos(angle);
                const float s = std::sin(angle);
                const glm::vec3 offset = body->orbitOffset;

                body->orbitOffset =
                        offset * c +
                        glm::cross(body->orbitUp, offset) * s +
                        body->orbitUp *
                        glm::dot(body->orbitUp, offset) *
                        (1.0f - c);

                const glm::vec3 target = body->orbitAnchor + body->orbitOffset;
                body->velocity = (target - body->position) / dt;

                const float speed = glm::length(body->velocity);
                constexpr float maxOrbitSpeed = 1000.0f;

                if (speed > maxOrbitSpeed) {
                    body->velocity *= maxOrbitSpeed / speed;
                }
            } else if (body->inFluid) {
                const float fluidAmount = glm::clamp(fluid * fluidDensityScale, 0.0f, 1.0f);
                const glm::vec3 up = -glm::normalize(gravity);

                // Much weaker gravity while submerged
                body->velocity += gravity * (0.15f * dt);

                // Mild buoyancy, mostly noticeable on lighter bodies
                const float buoyancyStrength = fluidBuoyancy * fluidAmount / glm::max(body->mass, 0.001f);
                body->velocity += up * buoyancyStrength * dt;

                // Strong linear drag
                const float dragStrength = fluidDrag * 7.0f * fluidAmount;
                float linearDragFactor = 1.0f - dragStrength * dt;
                linearDragFactor = glm::clamp(linearDragFactor, 0.3f, 1.0f);
                body->velocity *= linearDragFactor;

                // Extra quadratic drag for fast projectiles
                float speed = glm::length(body->velocity);
                if (speed > 0.001f) {
                    float quadraticDrop = speed * speed * 0.02f * fluidAmount * dt;
                    float newSpeed = glm::max(speed - quadraticDrop, 0.0f);
                    body->velocity *= (newSpeed / speed);
                }

                // Also damp spin in fluid
                body->angularVelocity *= glm::clamp(1.0f - 6.0f * dt * fluidAmount, 0.1f, 1.0f);
            } else {
                body->velocity += gravity * dt;
            }

            if (glm::length(body->angularVelocity) > 0.001f) {
                glm::quat spin = glm::quat(
                        0,
                        body->angularVelocity.x * dt * 0.5f,
                        body->angularVelocity.y * dt * 0.5f,
                        body->angularVelocity.z * dt * 0.5f
                );
                body->orientation += spin * body->orientation;
                body->orientation = glm::normalize(body->orientation);
            }

            // A spear points where it flies (mesh, probes and collision follow)
            if (body->useAxisProbes && glm::length(body->velocity) > 1.0f) {
                const glm::vec3 heading = glm::normalize(body->velocity);
                body->orientation = glm::normalize(glm::quat(body->probeAxis, heading) * body->orientation);
                body->probeAxis = heading;
            }

            body->prevPosition = body->position;
            const float stepScale = body->fluidSlowed ? 0.5f : 1.0f;
            body->fluidSlowed = false;
            glm::vec3 delta = body->velocity * dt * stepScale;
            float totalDist = glm::length(delta);

            if (totalDist > 1e-6f) {
                glm::vec3 dir = delta / totalDist;

                delta    = body->velocity * dt * stepScale;
                totalDist    = glm::length(delta);

                if (totalDist > 1e-6f) {
                    dir = delta / totalDist;

                    TRACY_CPU_ZONE("VoxelPhysics::Steps");

                    const float stepLen = 0.5f * VOXEL_SIZE;
                    const int   maxSteps = 25;

                    int steps = (int)std::ceil(totalDist / stepLen);
                    steps = glm::clamp(steps, 1, maxSteps);

                    bool hit = false;
                    glm::vec3 last = body->prevPosition;

                    for (int s = 1; s <= steps; ++s) {
                        float t = (float)s / (float)steps;
                        glm::vec3 p = body->prevPosition + delta * t;
                        if (bodyStepCallback) {
                            bodyStepCallback(body, last, p);   // this sub-step only
                        }
                        last = p;

                        // Piercing bodies are stopped by the step callback, not by world contact
                        if (body->shattered) {
                            body->position = p;
                            body->velocity = glm::vec3(0.0f);
                            body->stuck = true;
                            hit = true;
                            break;
                        }
                        if (body->useAxisProbes) {
                            body->position = p;
                            continue;
                        }

                        glm::vec3 n;
                        float pen;
                        int cx = chunkManager->worldToChunk(p.x);
                        int cy = chunkManager->worldToChunk(p.y);
                        int cz = chunkManager->worldToChunk(p.z);

                        ChunkCoord coord{cx, cy, cz};
                        const float impactVfxBaseCooldown = 2.0f;
                        Chunk* chunk = chunkManager->getOrCreateChunk(coord);
                        const bool inEmissive = (chunk && chunk->inEmissiveList);

                        if (sphereIntersectsWorld(*body, p, n, pen) && !inEmissive) {
                            body->orbitActive = false;
                            body->position = p;

                            float impactSpeed = glm::length(body->velocity);
                            glm::vec3 contactPoint = body->position - n * body->radius;
                            if (body->fluid && glm::dot(body->velocity, n) >= 0.0f) continue;
                            registerContact(chunkManager, *body, contactPoint, n, true);

                            if (voxelCollisionCallback && impactSpeed > 1.0f * VOXEL_SIZE && body->impactVfxCooldown <= 0.0f) {
                                body->impactVfxCooldown = impactVfxBaseCooldown;
                                voxelCollisionCallback(body, contactPoint, n, impactSpeed);
                            }

                            if (body->fluid) {
                                body->stuck = true;
                                body->velocity = glm::vec3(0.0f);
                                body->angularVelocity = glm::vec3(0.0f);
                                hit = true;
                                break;
                            }

                            if (body->material == 9) {
                                body->position = p;
                                hit = false;
                                continue;
                            }

                            if (body->stuck) {
                                body->velocity = glm::vec3(0.0f);
                                body->angularVelocity = glm::vec3(0.0f);
                                hit = true;
                                break;
                            }

                            if (body->useAxisProbes) {
                                body->stuck = true;
                                body->velocity = glm::vec3(0.0f);
                                body->angularVelocity = glm::vec3(0.0f);
                                hit = true;
                                break;
                            }

                            // Re-test after callback may have modified world.
                            glm::vec3 newNormal;
                            float newPenetration;
                            if (sphereIntersectsWorld(*body, p, newNormal, newPenetration)) {
                                resolveCollision(*body, newNormal, newPenetration, impactSpeed);
                                hit = true;
                                break;
                            } else {
                                body->position = p;
                                continue;
                            }
                        } else if(sphereIntersectsWorld(*body, p, n, pen))
                        {
                            body->orbitActive = false;
                            body->position = p;

                            float impactSpeed = glm::length(body->velocity) * VOXEL_SIZE;
                            //resolveCollision(*body, n, pen, impactSpeed);

                            /*if (voxelCollisionCallback && impactSpeed > 1.0f * VOXEL_SIZE) {
                                voxelCollisionCallback(body, body->position, n, impactSpeed);
                            }*/
                            /*if (voxelCollisionCallback && impactSpeed > 1.0f * VOXEL_SIZE && body->impactVfxCooldown <= 0.0f) {
                                glm::vec3 contactPoint = body->position - n * body->radius;
                                voxelCollisionCallback(body, contactPoint, n, impactSpeed);
                                body->impactVfxCooldown = 0.08f;
                            }*/

                            hit = true;
                            if (body->payload) {
                                registerContact(chunkManager, *body, p - n * body->radius, n, true);
                                body->velocity = glm::vec3(0.0f);
                                body->stuck = true;
                                break;
                            }
                            if (body->material < 7) {
                                removedBodies.push_back(body->id);
                                bodies[i] = std::move(bodies.back());
                                bodies.pop_back();
                                removedCurrentBody = true;
                                break;
                            }
                        }
                    }
                    if (removedCurrentBody) {
                        continue;
                    }

                    if (!hit) {
                        body->position = body->prevPosition + delta;
                    }
                }
            }
            doneMovement:;
            ++i;
        }

        TRACY_CPU_ZONE("VoxelPhysics::Body-Body Collisions");

        //  body-body collisions
        std::vector<VoxelPhysicsBody*> activeBodies;
        activeBodies.reserve(bodies.size());
        for (auto& up : bodies) {
            if (up && up->active) activeBodies.push_back(up.get());
        }

        for (size_t a = 0; a < activeBodies.size(); ++a) {
            for (size_t b = a + 1; b < activeBodies.size(); ++b) {
                VoxelPhysicsBody* bodyA = activeBodies[a];
                VoxelPhysicsBody* bodyB = activeBodies[b];

                if (bodyA->wormGroup != 0 && bodyA->wormGroup == bodyB->wormGroup) continue;

                if (bodyA->isAnchor || bodyB->isAnchor) {
                    if (bodyA->isAnchor && bodyB->isAnchor) continue;
                    VoxelPhysicsBody& anchor = bodyA->isAnchor ? *bodyA : *bodyB;
                    VoxelPhysicsBody& shot = bodyA->isAnchor ? *bodyB : *bodyA;
                    if (!shot.ownerSpell || shot.lastAnchorHit == anchor.id) continue;  // spells only

                    // Test along this step's path. Spears are tested at the tip.
                    const glm::vec3 tip = shot.useAxisProbes
                                          ? shot.probeAxis * (shot.probeLength * 0.5f)
                                          : glm::vec3(0.0f);
                    const float reach = shot.useAxisProbes
                                        ? 1.5f * VOXEL_SIZE
                                        : glm::min(shot.radius, 4.0f * VOXEL_SIZE) + 0.5f * VOXEL_SIZE;
                    const glm::vec3 from = shot.prevPosition + tip;
                    const glm::vec3 path = shot.position - shot.prevPosition;
                    const int samples = glm::clamp((int)std::ceil(glm::length(path) / VOXEL_SIZE), 1, 32);

                    for (int k = 0; k <= samples; ++k) {
                        const glm::vec3 p = from + path * (float(k) / float(samples));
                        const glm::vec3 offset = p - anchor.position;
                        const float distance = glm::length(offset);
                        const bool core = distance < anchor.radius + reach;
                        if (!core && !(anchor.anchorHitTest && anchor.anchorHitTest(p, reach))) continue;

                        const glm::vec3 normal = distance > 1e-4f ? offset / distance : glm::vec3(0, 1, 0);
                        const glm::vec3 incoming = glm::length(shot.velocity) > 0.5f
                                                   ? shot.velocity : shot.contactVelocity;
                        shot.lastAnchorHit = anchor.id;
                        if (anchor.payload && anchor.contactCooldown <= 0.0f) {
                            anchor.contactCooldown = 0.15f;
                            anchor.contactPending = true;
                            ++anchor.contactCount;
                            anchor.contactPoint = p;
                            anchor.contactNormal = normal;
                            anchor.contactVelocity = incoming;
                            anchor.contactMaterial = static_cast<uint32_t>(shot.material);
                        }
                        // With the construct gone, the bare core still deflects shots
                        const float into = glm::dot(shot.velocity, normal);
                        if (core && !shot.stuck && into < 0.0f) shot.velocity -= normal * (1.6f * into);
                        break;
                    }
                    continue;
                }

                if (bodyA->multicastGroup != 0 &&
                    bodyA->multicastGroup == bodyB->multicastGroup &&
                    (bodyA->groupCollisionGrace > 0.0f || bodyB->groupCollisionGrace > 0.0f)) continue;

                if (bodyA->fluid && bodyB->fluid) continue;
                float maxDist = bodyA->radius + bodyB->radius;
                glm::vec3 delta = bodyB->position - bodyA->position;
                float distSq = glm::dot(delta, delta);

                if (distSq > maxDist * maxDist) continue;

                glm::vec3 normal;
                float penetration;
                if (checkBodyBodyCollision(*bodyA, *bodyB, normal, penetration)) {
                    glm::vec3 contactPoint = (bodyA->position + bodyB->position) * 0.5f;
                    float impactSpeed = glm::length(bodyB->velocity - bodyA->velocity);

                    // Copies from the same cast never set off each other
                    if (bodyA->multicastGroup == 0 || bodyA->multicastGroup != bodyB->multicastGroup) {
                        registerContact(chunkManager, *bodyA, contactPoint, -normal, false);
                        registerContact(chunkManager, *bodyB, contactPoint, normal, false);
                    }

                    if (bodyA->fluid) bodyB->fluidSlowed = true;
                    if (bodyB->fluid) bodyA->fluidSlowed = true;
                    bool doResolve = true;
                    if (bodyBodyPreSolveCallback) {
                        doResolve = bodyBodyPreSolveCallback(bodyA, bodyB, contactPoint, normal, impactSpeed);
                    }

                    if (doResolve) {
                        resolveBodyBodyCollision(*bodyA, *bodyB, normal, penetration);
                    }
                }
            }
        }
    }

    bool VoxelPhysicsManager::sphereIntersectsWorld(
            const VoxelPhysicsBody& body,
            const glm::vec3& center,
            glm::vec3& outNormal,
            float& outPenetration)
    {
        TRACY_CPU_ZONE("VoxelPhysics::Sphere Intersects world");

        if (body.useAxisProbes) {
            TRACY_CPU_ZONE("VoxelPhysics::AxisProbes Intersects world");
            return axisProbesIntersectWorld(body, center, outNormal, outPenetration);
        }

        glm::vec3 n = sampleNormal(center);
        if (glm::length(n) < 1e-8f) n = glm::vec3(0,1,0);
        n = glm::normalize(n);

        glm::vec3 p = center - n * body.radius;

        float d = sampleDensityTrilinear(p);
        const float skin = 0.02f * VOXEL_SIZE;
        if (d <= skin) return false;

        outNormal = n;
        outPenetration = d;
        return true;
    }
    
    glm::vec3 VoxelPhysicsManager::sampleNormal(const glm::vec3& worldPos) {
        const float e = VOXEL_SIZE * 0.5f;

        float dx = sampleDensityTrilinear(worldPos + glm::vec3(e, 0, 0)) -
                   sampleDensityTrilinear(worldPos - glm::vec3(e, 0, 0));
        float dy = sampleDensityTrilinear(worldPos + glm::vec3(0, e, 0)) -
                   sampleDensityTrilinear(worldPos - glm::vec3(0, e, 0));
        float dz = sampleDensityTrilinear(worldPos + glm::vec3(0, 0, e)) -
                   sampleDensityTrilinear(worldPos - glm::vec3(0, 0, e));

        glm::vec3 grad(dx, dy, dz);
        float len = glm::length(grad);

        if (len < 1e-6f) {
            return glm::vec3(0, 1, 0);
        }

        return -glm::normalize(grad);
    }

    bool VoxelPhysicsManager::checkCapsuleCollision(
            const VoxelPhysicsBody& body,
            glm::vec3& outNormal,
            float& outPenetration
    ) {


        float halfHeight = 0.0f;
        glm::vec3 axis = glm::vec3(0, 1, 0);

        if (body.shapeType == VoxelPhysicsBody::ShapeType::BOX) {
            if (body.shapeExtents.y > body.shapeExtents.x && body.shapeExtents.y > body.shapeExtents.z) {
                halfHeight = body.shapeExtents.y;
                axis = glm::vec3(0, 1, 0);
            } else if (body.shapeExtents.x > body.shapeExtents.z) {
                halfHeight = body.shapeExtents.x;
                axis = glm::vec3(1, 0, 0);
            } else {
                halfHeight = body.shapeExtents.z;
                axis = glm::vec3(0, 0, 1);
            }
        }

        axis = glm::normalize(glm::mat3_cast(body.orientation) * axis);

        glm::vec3 p0 = body.position - axis * halfHeight;
        glm::vec3 p1 = body.position + axis * halfHeight;

        float segmentLength = glm::length(p1 - p0);

        const float maxStep = VOXEL_SIZE * 1.75f;
        int steps = glm::max(4, (int)std::ceil(segmentLength / maxStep + 1));

        float bestPenetration = -std::numeric_limits<float>::infinity();
        glm::vec3 bestSamplePos = body.position;

        for (int i = 0; i <= steps; ++i) {
            float t = (steps > 0) ? (float)i / (float)steps : 0.5f;
            glm::vec3 samplePos = glm::mix(p0, p1, t);

            float sdf = sampleDensityTrilinear(samplePos);
            float signedDist = sdf - body.radius;

            if (signedDist > bestPenetration) {
                bestPenetration = signedDist;
                bestSamplePos = samplePos;
            }

            // Early exit if deep penetration
            if (bestPenetration > VOXEL_SIZE * .0f) break;
        }

        const float skinWidth = 1.00f * VOXEL_SIZE;
        if (bestPenetration <= skinWidth) {
            return false;
        }

        glm::vec3 normal = sampleNormal(bestSamplePos);

        const float smoothEps = VOXEL_SIZE * 0.75f;
        glm::vec3 n1 = sampleNormal(bestSamplePos + normal * smoothEps);
        glm::vec3 n2 = sampleNormal(bestSamplePos - normal * smoothEps);
        normal = glm::normalize(normal + 0.5f * n1 + 0.5f * n2);

        const float maxPush = VOXEL_SIZE * 2.0f;
        float penetration = glm::min(bestPenetration, maxPush);

        outNormal = normal;
        outPenetration = penetration;

        return true;
    }

    bool VoxelPhysicsManager::checkBodyBodyCollision(
            VoxelPhysicsBody& bodyA,
            VoxelPhysicsBody& bodyB,
            glm::vec3& outNormal,
            float& outPenetration
    ) {
        // Spears collide as a thin capsule along their axis, not as a huge sphere
        const auto closest = [](const VoxelPhysicsBody& b, const glm::vec3& to, float& r) {
            if (!b.useAxisProbes) { r = b.radius; return b.position; }
            const glm::vec3 ab = b.probeAxis * b.probeLength;
            const glm::vec3 a = b.position - ab * 0.5f;
            r = b.probeRadius * 0.5f;
            return a + ab * glm::clamp(glm::dot(to - a, ab) / glm::dot(ab, ab), 0.0f, 1.0f);
        };
        float radiusA, radiusB;
        const glm::vec3 pointA = closest(bodyA, bodyB.position, radiusA);
        const glm::vec3 pointB = closest(bodyB, pointA, radiusB);

        glm::vec3 AtoB = pointB - pointA;
        float distance = glm::length(AtoB);

        float minDist = radiusA + radiusB;

        if (distance >= minDist) {
            return false;
        }

        outPenetration = minDist - distance;

        if (distance > 0.0001f) {
            outNormal = AtoB / distance;
        } else {
            outNormal = glm::vec3(0, 1, 0);
        }

        return true;
    }

    void VoxelPhysicsManager::resolveBodyBodyCollision(
            VoxelPhysicsBody& bodyA,
            VoxelPhysicsBody& bodyB,
            const glm::vec3& normal,
            float penetration
    ) {
        TRACY_CPU_ZONE("VoxelPhysics::Resolve Body-Body Collisions");

        const bool soft = bodyA.fluid || bodyB.fluid;

        float totalMass = bodyA.mass + bodyB.mass;
        float massRatioA = bodyB.mass / totalMass;
        float massRatioB = bodyA.mass / totalMass;

        if (!soft) {
            bodyA.position -= normal * penetration * massRatioA;
            bodyB.position += normal * penetration * massRatioB;
        }

        glm::vec3 relativeVel = bodyB.velocity - bodyA.velocity;
        float velAlongNormal = glm::dot(relativeVel, normal);

        if (velAlongNormal > 0) {
            return;
        }

        float restitution = (bodyA.restitution + bodyB.restitution) * 0.5f;

        float j = -(1.0f + restitution) * velAlongNormal;
        j /= (1.0f / bodyA.mass + 1.0f / bodyB.mass);
        if (soft) j = 0.0f;

        glm::vec3 impulse = j * normal;
        bodyA.velocity -= impulse / bodyA.mass;
        bodyB.velocity += impulse / bodyB.mass;

        glm::vec3 tangent = relativeVel - normal * velAlongNormal;
        if (!soft && glm::length(tangent) > 0.001f) {
            tangent = glm::normalize(tangent);

            float friction = (bodyA.friction + bodyB.friction) * 0.5f;
            float jt = -glm::dot(relativeVel, tangent);
            jt /= (1.0f / bodyA.mass + 1.0f / bodyB.mass);

            jt = glm::clamp(jt, -j * friction, j * friction);

            glm::vec3 frictionImpulse = jt * tangent;
            bodyA.velocity -= frictionImpulse / bodyA.mass;
            bodyB.velocity += frictionImpulse / bodyB.mass;
        }

        glm::vec3 contactPoint = (bodyA.position + bodyB.position) * 0.5f;
        glm::vec3 rA = contactPoint - bodyA.position;
        glm::vec3 rB = contactPoint - bodyB.position;

        bodyA.angularVelocity += glm::cross(rA, impulse) / (bodyA.mass * bodyA.radius);
        bodyB.angularVelocity -= glm::cross(rB, impulse) / (bodyB.mass * bodyB.radius);

        const float impactVfxBaseCooldown = 2.0f;

        if (bodyBodyCollisionCallback&&(bodyA.impactVfxCooldown<=0.0f||bodyB.impactVfxCooldown<=0.0f)) {
            bodyA.impactVfxCooldown = impactVfxBaseCooldown;
            bodyB.impactVfxCooldown = impactVfxBaseCooldown;

            float impactSpeed = glm::length(relativeVel);
            bodyBodyCollisionCallback(
                    &bodyA,
                    &bodyB,
                    contactPoint,
                    normal,
                    impactSpeed,
                    glm::max(-velAlongNormal, 0.0f)
            );
        }
    }

    float VoxelPhysicsManager::sampleFluidDensityTrilinear(const glm::vec3& worldPos) {
        TRACY_CPU_ZONE("VoxelPhysics::sample Fluid Density");
        if (!chunkManager) return -1000.0f;

        const float chunkWorldSize = CHUNK_SIZE * VOXEL_SIZE;

        int baseCX = static_cast<int>(std::floor(worldPos.x / chunkWorldSize));
        int baseCY = static_cast<int>(std::floor(worldPos.y / chunkWorldSize));
        int baseCZ = static_cast<int>(std::floor(worldPos.z / chunkWorldSize));

        ChunkCoord baseCoord{baseCX, baseCY, baseCZ};
        glm::vec3 chunkMin(
                baseCoord.x * chunkWorldSize,
                baseCoord.y * chunkWorldSize,
                baseCoord.z * chunkWorldSize
        );

        glm::vec3 local = (worldPos - chunkMin) / VOXEL_SIZE;

        float fx = local.x - std::floor(local.x);
        float fy = local.y - std::floor(local.y);
        float fz = local.z - std::floor(local.z);

        int ix = static_cast<int>(std::floor(local.x));
        int iy = static_cast<int>(std::floor(local.y));
        int iz = static_cast<int>(std::floor(local.z));

        auto sampleCorner = [&](int dx, int dy, int dz) -> float {
            glm::vec3 cornerWorld =
                    chunkMin + glm::vec3((float)(ix + dx), (float)(iy + dy), (float)(iz + dz)) * VOXEL_SIZE;

            int cx = static_cast<int>(std::floor(cornerWorld.x / chunkWorldSize));
            int cy = static_cast<int>(std::floor(cornerWorld.y / chunkWorldSize));
            int cz = static_cast<int>(std::floor(cornerWorld.z / chunkWorldSize));

            ChunkCoord coord{cx, cy, cz};
            Chunk* chunk = chunkManager->getOrCreateChunk (coord);
            if (!chunk || chunk->isCleared || !chunk->voxelData) {
                return -1000.0f;
            }

            glm::vec3 chunkOrigin(
                    coord.x * chunkWorldSize,
                    coord.y * chunkWorldSize,
                    coord.z * chunkWorldSize
            );

            glm::vec3 localCorner = (cornerWorld - chunkOrigin) / VOXEL_SIZE;

            int lx = glm::clamp((int)std::round(localCorner.x), 0, CHUNK_SIZE);
            int ly = glm::clamp((int)std::round(localCorner.y), 0, CHUNK_SIZE);
            int lz = glm::clamp((int)std::round(localCorner.z), 0, CHUNK_SIZE);

            return chunk->voxels(lx,ly,lz).fluidDensity;
        };

        float samples[2][2][2];
        for (int dx = 0; dx <= 1; ++dx) {
            for (int dy = 0; dy <= 1; ++dy) {
                for (int dz = 0; dz <= 1; ++dz) {
                    samples[dx][dy][dz] = sampleCorner(dx, dy, dz);
                }
            }
        }

        auto lerp = [](float a, float b, float t) {
            return a + (b - a) * t;
        };

        float c00 = lerp(samples[0][0][0], samples[1][0][0], fx);
        float c10 = lerp(samples[0][1][0], samples[1][1][0], fx);
        float c01 = lerp(samples[0][0][1], samples[1][0][1], fx);
        float c11 = lerp(samples[0][1][1], samples[1][1][1], fx);

        float c0 = lerp(c00, c10, fy);
        float c1 = lerp(c01, c11, fy);

        return lerp(c0, c1, fz);
    }

    bool VoxelPhysicsManager::isPointInFluid(const glm::vec3& worldPos) {
        return sampleFluidDensityTrilinear(worldPos) >= 0.0f;
    }

    void VoxelPhysicsManager::configureAxisProbes(VoxelPhysicsBody& body, const glm::vec3& axis,
                                                  float length, float radius) {
        if (glm::dot(axis, axis) < 1e-8f || length <= 0.0f || radius < 0.0f) {
            body.useAxisProbes = false;
            return;
        }
        body.useAxisProbes = true;
        body.probeAxis = glm::normalize(axis);
        body.probeLength = length;
        body.probeRadius = radius;
    }

    bool VoxelPhysicsManager::axisProbesIntersectWorld(
            const VoxelPhysicsBody& body, const glm::vec3& center,
            glm::vec3& outNormal, float& outPenetration)
    {
        // `center` is the body midpoint; the axis runs base to tip.
        const float skin = 0.02f * VOXEL_SIZE;
        const glm::vec3 axis = body.probeAxis;
        const glm::vec3 base = center - axis * (body.probeLength * 0.5f);
        const glm::vec3 ref = std::abs(axis.y) < 0.9f ? glm::vec3(0, 1, 0) : glm::vec3(1, 0, 0);
        const glm::vec3 u = glm::normalize(glm::cross(axis, ref));
        const glm::vec3 v = glm::cross(u, axis);

        bool hit = false;
        float bestDepth = skin;
        glm::vec3 bestNormal(0.0f);

        auto test = [&](const glm::vec3& p) {
            const float d = sampleDensityTrilinear(p);
            if (d > bestDepth) {
                bestDepth = d;
                bestNormal = sampleNormal(p);
                hit = true;
            }
        };

        constexpr int shaftSamples = 4;
        constexpr int rimSamples = 6;
        test(base + axis * body.probeLength);
        for (int i = 0; i <= shaftSamples; ++i)
            test(base + axis * (body.probeLength * i / shaftSamples));
        for (int i = 0; i < rimSamples; ++i) {
            const float a = glm::two_pi<float>() * i / rimSamples;
            test(base + (u * std::cos(a) + v * std::sin(a)) * body.probeRadius);
        }

        if (!hit) return false;
        if (glm::length(bestNormal) < 1e-8f) bestNormal = glm::vec3(0, 1, 0);
        outNormal = glm::normalize(bestNormal);
        outPenetration = bestDepth;
        return true;
    }
}