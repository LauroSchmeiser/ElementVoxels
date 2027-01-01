#include <algorithm>
#include "Game.h"
#include "CharacterController.h"
#include "physics/VoxelCollision.h"


namespace gl3 {
    CharacterController::CharacterController(FixedGridChunkManager *chunkMgr, VoxelPhysicsManager *physicsMgr,
                                             float height, float radius)
            : height(height), radius(radius), currentHeight(height), defaultHeight(height),
              chunkManager(chunkMgr), physicsManager(physicsMgr) {
    }

    static float distancePointSegment(const glm::vec3 &p, const glm::vec3 &a, const glm::vec3 &b, glm::vec3 &outClosest) {
        glm::vec3 ab = b - a;
        float abLenSq = glm::dot(ab, ab);
        if (abLenSq < 1e-8f) {
            outClosest = a;
            return glm::length(p - a);
        }

        float t = glm::dot(p - a, ab) / abLenSq;
        t = glm::clamp(t, 0.0f, 1.0f);
        outClosest = a + t * ab;
        return glm::length(p - outClosest);
    }

    static float clamp01(float t) { return glm::clamp(t, 0.0f, 1.0f); }

    static float closestPointsSegmentSegment(
            const glm::vec3& p0, const glm::vec3& p1,
            const glm::vec3& q0, const glm::vec3& q1,
            glm::vec3& outP, glm::vec3& outQ
    ) {
        const glm::vec3 u = p1 - p0;
        const glm::vec3 v = q1 - q0;
        const glm::vec3 w = p0 - q0;

        const float a = glm::dot(u,u); // always >= 0
        const float b = glm::dot(u,v);
        const float c = glm::dot(v,v); // always >= 0
        const float d = glm::dot(u,w);
        const float e = glm::dot(v,w);

        const float D = a*c - b*b;
        float sc, sN, sD = D;
        float tc, tN, tD = D;

        const float EPS = 1e-8f;

        // compute the line parameters of the two closest points
        if (D < EPS) {
            // almost parallel
            sN = 0.0f; sD = 1.0f;
            tN = e;    tD = c;
        } else {
            sN = (b*e - c*d);
            tN = (a*e - b*d);
            if (sN < 0.0f) { sN = 0.0f; tN = e; tD = c; }
            else if (sN > sD) { sN = sD; tN = e + b; tD = c; }
        }

        if (tN < 0.0f) {
            tN = 0.0f;
            if (-d < 0.0f) sN = 0.0f;
            else if (-d > a) sN = sD;
            else { sN = -d; sD = a; }
        } else if (tN > tD) {
            tN = tD;
            if ((-d + b) < 0.0f) sN = 0.0f;
            else if ((-d + b) > a) sN = sD;
            else { sN = (-d + b); sD = a; }
        }

        sc = (std::abs(sN) < EPS ? 0.0f : sN / sD);
        tc = (std::abs(tN) < EPS ? 0.0f : tN / tD);

        outP = p0 + sc * u;
        outQ = q0 + tc * v;

        return glm::length(outP - outQ);
    }

    static float getSolidDensityAtWorld(FixedGridChunkManager *chunkManager, const glm::vec3 &worldPos) {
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

        glm::vec3 chunkMin = glm::vec3(coord.x * chunkWorldSize,
                                       coord.y * chunkWorldSize,
                                       coord.z * chunkWorldSize);

        glm::vec3 local = (worldPos - chunkMin) / VOXEL_SIZE;

        int ix = static_cast<int>(std::lround(local.x));
        int iy = static_cast<int>(std::lround(local.y));
        int iz = static_cast<int>(std::lround(local.z));

        ix = glm::clamp(ix, 0, CHUNK_SIZE);
        iy = glm::clamp(iy, 0, CHUNK_SIZE);
        iz = glm::clamp(iz, 0, CHUNK_SIZE);

        const Voxel& v = chunk->voxels(ix,iy,iz);

        // Air keeps its own density, so the surface matches the rendered mesh
        if (v.type == 0) return std::min(v.density, -1.0f);
        return v.density;
    }


    static float sampleFluidDensityAtWorld(FixedGridChunkManager *chunkManager, const glm::vec3 &worldPos) {
        if (!chunkManager) return -1000.0f;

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

        auto sampleCorner = [&](int dx, int dy, int dz) -> float {
            glm::vec3 cornerWorld = chunkMin + glm::vec3((float)(ix + dx), (float)(iy + dy), (float)(iz + dz)) * VOXEL_SIZE;
            int cx = static_cast<int>(std::floor(cornerWorld.x / chunkWorldSize));
            int cy = static_cast<int>(std::floor(cornerWorld.y / chunkWorldSize));
            int cz = static_cast<int>(std::floor(cornerWorld.z / chunkWorldSize));
            ChunkCoord coord{cx, cy, cz};
            Chunk *chunk = chunkManager->getChunk(coord);
            if (!chunk || chunk->isCleared || !chunk->voxelData) {
                return -1000.0f;
            }
            glm::vec3 chunkOrigin = glm::vec3(coord.x * chunkWorldSize, coord.y * chunkWorldSize, coord.z * chunkWorldSize);
            glm::vec3 localCorner = (cornerWorld - chunkOrigin) / VOXEL_SIZE;
            int lx = glm::clamp((int)std::round(localCorner.x), 0, CHUNK_SIZE);
            int ly = glm::clamp((int)std::round(localCorner.y), 0, CHUNK_SIZE);
            int lz = glm::clamp((int)std::round(localCorner.z), 0, CHUNK_SIZE);
            return chunk->voxels(lx,ly,lz).fluidDensity;
        };

        float samples[2][2][2];
        for (int dx = 0; dx <= 1; ++dx)
            for (int dy = 0; dy <= 1; ++dy)
                for (int dz = 0; dz <= 1; ++dz)
                    samples[dx][dy][dz] = sampleCorner(dx, dy, dz);

        auto lerp = [](float a, float b, float t) { return a + (b - a) * t; };

        float c00 = lerp(samples[0][0][0], samples[1][0][0], fx);
        float c10 = lerp(samples[0][1][0], samples[1][1][0], fx);
        float c01 = lerp(samples[0][0][1], samples[1][0][1], fx);
        float c11 = lerp(samples[0][1][1], samples[1][1][1], fx);

        float c0 = lerp(c00, c10, fy);
        float c1 = lerp(c01, c11, fy);

        return lerp(c0, c1, fz);
    }

    static float getDensityAtWorld(FixedGridChunkManager *chunkManager, const glm::vec3 &worldPos) {
        if (!chunkManager) return -10000.0f;

        const float chunkWorldSize = CHUNK_SIZE * VOXEL_SIZE;
        int cx = static_cast<int>(std::floor(worldPos.x / chunkWorldSize));
        int cy = static_cast<int>(std::floor(worldPos.y / chunkWorldSize));
        int cz = static_cast<int>(std::floor(worldPos.z / chunkWorldSize));

        ChunkCoord coord{cx, cy, cz};
        Chunk *chunk = chunkManager->getOrCreateChunk(coord);
        if (!chunk) return -10000.0f;

        glm::vec3 chunkMin = glm::vec3(coord.x * chunkWorldSize,
                                       coord.y * chunkWorldSize,
                                       coord.z * chunkWorldSize);

        glm::vec3 local = (worldPos - chunkMin) / VOXEL_SIZE;

        // Round to nearest integer sample (we expect caller to provide exact voxel corner positions)
        int ix = static_cast<int>(std::lround(local.x));
        int iy = static_cast<int>(std::lround(local.y));
        int iz = static_cast<int>(std::lround(local.z));

        // Clamp to available sample range [0 .. CHUNK_SIZE]
        ix = glm::clamp(ix, 0, CHUNK_SIZE);
        iy = glm::clamp(iy, 0, CHUNK_SIZE);
        iz = glm::clamp(iz, 0, CHUNK_SIZE);

        return chunk->voxels(ix,iy,iz).density;
    }

    // Trilinear sample of the density field at arbitrary world position.
    static float sampleDensityAtWorld(FixedGridChunkManager *chunkManager, const glm::vec3 &worldPos) {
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
                    samples[dx][dy][dz] = getSolidDensityAtWorld(chunkManager, cornerWorld);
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

    static glm::vec3 sampleNormalAtWorld(FixedGridChunkManager *chunkManager, const glm::vec3 &worldPos) {
        const float e = VOXEL_SIZE * 0.5f;
        float dx = sampleDensityAtWorld(chunkManager, worldPos + glm::vec3(e, 0, 0)) -
                   sampleDensityAtWorld(chunkManager, worldPos - glm::vec3(e, 0, 0));
        float dy = sampleDensityAtWorld(chunkManager, worldPos + glm::vec3(0, e, 0)) -
                   sampleDensityAtWorld(chunkManager, worldPos - glm::vec3(0, e, 0));
        float dz = sampleDensityAtWorld(chunkManager, worldPos + glm::vec3(0, 0, e)) -
                   sampleDensityAtWorld(chunkManager, worldPos - glm::vec3(0, 0, e));
        glm::vec3 grad(dx, dy, dz);

        float len = glm::length(grad);
        if (len < 1e-6f) {
            return glm::vec3(0.0f, 1.0f, 0.0f);
        }

        return -glm::normalize(grad);
    }

    static auto solidField(FixedGridChunkManager *chunkManager) {
        return [chunkManager](const glm::ivec3 &corner) {
            return getSolidDensityAtWorld(chunkManager, glm::vec3(corner) * VOXEL_SIZE);
        };
    }

    bool CharacterController::checkCollision(const glm::vec3 &testPosition,
                                             glm::vec3 &outNormal,
                                             float &outPenetration) const {
        if (!chunkManager) return false;

        const float halfSegment = glm::max(0.0f, (currentHeight * 0.5f) - radius);
        const glm::vec3 up = getMovementUpDirection();
        glm::vec3 normal = up;
        float depth = 0.0f;
        if (!voxelcollision::capsuleContact(solidField(chunkManager), VOXEL_SIZE,
                                            testPosition - up * halfSegment,
                                            testPosition + up * halfSegment,
                                            radius, up, normal, depth)) {
            return false;
        }
        if (depth <= 0.01f * VOXEL_SIZE) return false;

        outNormal = normal;
        outPenetration = glm::min(depth, settings.collisionMaxPush);
        return true;
    }

    bool CharacterController::checkIfGrounded() const {
        if (!chunkManager) return false;

        const glm::vec3 up = state.isSurfaceAdhered ? glm::normalize(state.adheredNormal)
                                                    : getMovementUpDirection();
        const float halfSegment = glm::max(0.0f, (currentHeight * 0.5f) - radius);

        glm::vec3 point, normal;
        float distance = 0.0f;
        return voxelcollision::support(solidField(chunkManager), VOXEL_SIZE,
                                       state.position - up * halfSegment, radius + 0.4f,
                                       up, 0.35f, point, normal, distance);
    }

    glm::vec3 CharacterController::getCameraPosition() const {
        const glm::vec3 up = state.isSurfaceAdhered
                             ? getUpDirection()
                             : getMovementUpDirection();

        return state.position + up * getEyeHeight();
    }

    void CharacterController::resolveCollisions() {
        state.hasWorldContact = false;
        state.currentContactMaterial = 0;
        state.currentContactType = 0;

        const int maxIterations = 4;  // Reduced from 8

        for (int i = 0; i < maxIterations; i++) {
            glm::vec3 normal;
            float penetration;
            bool collided = false;

            if (checkCollision(state.position, normal, penetration)) {
                glm::vec3 up = getMovementUpDirection();
                float halfSegment = glm::max(0.0f, (currentHeight * 0.5f) - radius);

                glm::vec3 bottomSphereCenter = state.position - up * halfSegment;
                glm::vec3 topSphereCenter = state.position + up * halfSegment;

                float approachSpeed = glm::max(0.0f, -glm::dot(state.velocity, normal));
                state.lastApproachSpeed = glm::max(state.lastApproachSpeed, approachSpeed);

                // Push out fully: a partial push left the capsule inside the surface
                state.position += normal * penetration;

                float velDotNormal = glm::dot(state.velocity, normal);
                if (velDotNormal < 0) {
                    state.velocity -= normal * velDotNormal;
                }

                glm::vec3 capsuleSeg = topSphereCenter - bottomSphereCenter;
                float capsuleSegLenSq = glm::dot(capsuleSeg, capsuleSeg);

                glm::vec3 contactPoint;
                if (capsuleSegLenSq > 1e-6f) {
                    glm::vec3 surfacePointEstimate = state.position - normal * radius;
                    float t = glm::clamp(
                            glm::dot(surfacePointEstimate - bottomSphereCenter, capsuleSeg) / capsuleSegLenSq,
                            0.0f, 1.0f
                    );
                    glm::vec3 closestOnSegment = bottomSphereCenter + capsuleSeg * t;
                    contactPoint = closestOnSegment - normal * radius;
                } else {
                    contactPoint = state.position - normal * radius;
                }

                state.currentContactPoint = contactPoint;
                state.currentContactNormal = normal;
                state.currentContactMaterial = Game::sampleMaterialAtWorld(chunkManager, contactPoint - normal * (0.5f * VOXEL_SIZE));
                state.currentContactType = Game::sampleTypeAtWorld(chunkManager, contactPoint - normal * (0.5f * VOXEL_SIZE));
                state.hasWorldContact = true;

                if (shouldLandOnContact(normal, approachSpeed)) {
                    beginSurfaceAdhesion(contactPoint, normal);
                }

                collided = true;
            }

            VoxelPhysicsBody *collidingBody = nullptr;
            if (checkPhysicsBodyCollision(state.position, normal, penetration, &collidingBody)) {
                float pushAmount = penetration * settings.collisionSoftness;
                state.position += normal * (pushAmount + 0.0001f);

                float velDotNormal = glm::dot(state.velocity, normal);
                if (velDotNormal < 0) {
                    state.velocity -= normal * velDotNormal * 0.5f;
                }

                if (playerBodyCollisionCallback && collidingBody) {
                    float playerSpeed = glm::length(state.velocity);
                    glm::vec3 contactPoint = state.position - normal * radius;
                    playerBodyCollisionCallback(collidingBody, contactPoint, normal, playerSpeed);
                }

                collided = true;
            }

            if (!collided) break;
        }
    }

    glm::vec3 CharacterController::calculateWishVelocity(
            const glm::vec3& moveInput,
            const glm::vec3& cameraForward,
            const glm::vec3& cameraRight) const {
        constexpr float epsilon = 1e-6f;

        if (!state.isSurfaceAdhered) {
            glm::vec3 forward = cameraForward;
            if (glm::length(forward) > epsilon) {
                forward = glm::normalize(forward);
            } else {
                forward = glm::vec3(0.0f, 0.0f, -1.0f);
            }

            glm::vec3 right = cameraRight - forward * glm::dot(cameraRight, forward);
            if (glm::length(right) > epsilon) {
                right = glm::normalize(right);
            } else {
                glm::vec3 fallbackUp =
                        std::abs(forward.y) < 0.99f
                        ? glm::vec3(0.0f, 1.0f, 0.0f)
                        : glm::vec3(1.0f, 0.0f, 0.0f);

                right = glm::normalize(glm::cross(forward, fallbackUp));
            }

            glm::vec3 wishDir =
                    forward * moveInput.z +
                    right * moveInput.x;

            // Optional free-flight vertical input.
            if (std::abs(moveInput.y) > epsilon) {
                glm::vec3 gravityUp = -settings.gravityDir;
                if (glm::length(gravityUp) > epsilon) {
                    gravityUp = glm::normalize(gravityUp);
                } else {
                    gravityUp = glm::vec3(0.0f, 1.0f, 0.0f);
                }

                wishDir += gravityUp * moveInput.y;
            }

            return glm::length(wishDir) > epsilon
                   ? glm::normalize(wishDir)
                   : glm::vec3(0.0f);
        }

        glm::vec3 moveUp = state.adheredNormal;
        if (glm::length(moveUp) > epsilon) {
            moveUp = glm::normalize(moveUp);
        } else {
            moveUp = glm::vec3(0.0f, 1.0f, 0.0f);
        }

        glm::vec3 right = cameraRight - moveUp * glm::dot(cameraRight, moveUp);

        if (glm::length(right) > epsilon) {
            right = glm::normalize(right);
        } else {
            glm::vec3 forward = cameraForward - moveUp * glm::dot(cameraForward, moveUp);

            if (glm::length(forward) > epsilon) {
                forward = glm::normalize(forward);
            } else {
                glm::vec3 reference = std::abs(moveUp.y) < 0.99f
                                      ? glm::vec3(0, 1, 0)
                                      : glm::vec3(1, 0, 0);
                forward = glm::normalize(glm::cross(reference, moveUp));
            }

            right = glm::normalize(glm::cross(forward, moveUp));
        }

        glm::vec3 forward = glm::normalize(glm::cross(moveUp, right));

        glm::vec3 wishDir =
                forward * moveInput.z +
                right * moveInput.x;

        return glm::length(wishDir) > epsilon
               ? glm::normalize(wishDir)
               : glm::vec3(0.0f);
    }

    void CharacterController::applyFriction(float deltaTime) {
        float speed = glm::length(state.velocity);
        if (speed <= 0.01f) return;

        float drop = 0.0f;
        if (state.isInFluid) {
            drop = speed * (settings.fluidResistance * 0.5f) * deltaTime;
            drop += speed * speed * 0.01f * deltaTime;
        } else if (state.isGrounded) {
            if (state.isSurfaceAdhered) {
                drop = speed * settings.adheredFriction * deltaTime;
            } else {
                drop = speed * settings.friction * deltaTime;
            }
        } else {
            drop = speed * settings.airFriction * deltaTime;
        }

        float newSpeed = glm::max(speed - drop, 0.0f);

        if (state.isSurfaceAdhered) {
            newSpeed = glm::min(newSpeed, settings.adheredMaxSpeed);
        }

        state.velocity *= newSpeed / speed;
    }

    void CharacterController::accelerate(const glm::vec3 &wishDir, float wishSpeed,
                                         float accel, float deltaTime) {
        float currentSpeed = glm::dot(state.velocity, wishDir);
        float addSpeed = wishSpeed - currentSpeed;

        if (addSpeed <= 0) return;

        float accelSpeed = accel * wishSpeed * deltaTime;
        accelSpeed = glm::min(accelSpeed, addSpeed);

        state.velocity += wishDir * accelSpeed;
    }

    void CharacterController::move(float deltaTime) {
        // Check if player is in fluid
        bool wasInFluid = state.isInFluid;
        state.isInFluid = isPointInFluid(chunkManager, state.position);
        state.immersedMaterial = state.isInFluid
                                 ? Game::sampleMaterialAtWorld(chunkManager, state.position)
                                 : 0u;

        if(!wasInFluid&&state.isInFluid)
        {
            SoLoud::handle h = g_SoundManager.playSound3D(
                    SoundID::WaterSplash,
                    state.position,
                    1.0f,
                    1.0f
            );
        }

        // Update fluid depth and normal
        if (state.isInFluid) {
            // Sample fluid density at several points to determine depth
            glm::vec3 up = getMovementUpDirection();
            float depthSamples = 0.0f;
            float totalDensity = 0.0f;

            // Sample along a line going upward from the player
            for (int i = 0; i <= 10; ++i) {
                float t = (float)i / 10.0f;
                glm::vec3 samplePos = state.position + up * t * radius * 2.0f;
                float d = getFluidDensityAtWorld(chunkManager, samplePos);
                if (d > 0.0f) {
                    totalDensity += d;
                    depthSamples += 1.0f;
                }
            }
            state.fluidDepth = depthSamples > 0.0f ? totalDensity / depthSamples : 0.0f;

            // Get fluid surface normal (where density goes from positive to zero)
            state.fluidNormal = getFluidNormalAtWorld(chunkManager, state.position);
        } else {
            state.fluidDepth = 0.0f;
        }

        // Apply gravity with fluid buoyancy
        float gravityMultiplier = 1.0f;
        float velAlongGravity = glm::dot(state.velocity, settings.gravityDir);

        if (state.isInFluid) {
            // Apply buoyancy (upward force) - only if not swimming manually
            float buoyancyForce = settings.fluidBuoyancy * state.fluidDepth * settings.fluidDensity;
            state.velocity += -settings.gravityDir * buoyancyForce * deltaTime;

            // Reduce gravity in fluid
            gravityMultiplier = 0.2f; // 20% gravity in water
        } else if (state.isAirSlamming) {
            gravityMultiplier = settings.airSlamGravityMultiplier;
        } else if (!state.isGrounded && velAlongGravity > 0.0f) {
            gravityMultiplier = settings.fallingGravityMultiplier;
        }

        if (!state.isGrounded && !state.isInFluid) {
            state.velocity += settings.gravityDir * settings.gravity * gravityMultiplier * deltaTime;

            float alongGrav = glm::dot(state.velocity, settings.gravityDir);
            if (alongGrav > settings.terminalVelocity) {
                glm::vec3 lateral = state.velocity - settings.gravityDir * alongGrav;
                state.velocity = lateral + settings.gravityDir * settings.terminalVelocity;
            }
        }

        bool inFluidSpell = false;
        if (physicsManager) {
            for (const auto &upBody : physicsManager->getBodies()) {
                const VoxelPhysicsBody *body = upBody.get();
                if (!body || !body->active || !body->fluid) continue;

                const glm::vec3 d = glm::abs(body->position - state.position);
                inFluidSpell = body->shapeType == VoxelPhysicsBody::ShapeType::BOX
                               ? glm::all(glm::lessThan(d, body->shapeExtents + radius))
                               : glm::length(d) < body->radius + radius;
                if (inFluidSpell) break;
            }
        }

        // Apply fluid resistance (drag) - MUCH stronger in fluid
        if (state.isInFluid || inFluidSpell) {
            float speed = glm::length(state.velocity);
            if (speed > 0.001f) {
                // Stronger drag in fluid
                float dragFactor = 1.0f - settings.fluidResistance * deltaTime * 3.0f;
                dragFactor = glm::max(dragFactor, 0.1f);
                state.velocity *= dragFactor;
            }
        }

        // Update position with collision sliding (same as before)
        glm::vec3 moveStep = state.velocity * deltaTime;
        glm::vec3 newPosition = state.position;

        const float stepSize = 0.5f;
        int steps = glm::max(1, static_cast<int>(glm::length(moveStep) / stepSize));
        glm::vec3 step = moveStep / static_cast<float>(steps);

        for (int i = 0; i < steps; i++) {
            newPosition += step;

            // Check solid collision (fluid is ignored for solid collision)
            glm::vec3 normal;
            float penetration;
            if (checkCollision(newPosition, normal, penetration)) {
                // Slide along collision plane
                glm::vec3 remainingStep = step * (static_cast<float>(steps - i - 1) / static_cast<float>(steps));

                float intoCollision = glm::dot(remainingStep, normal);
                remainingStep -= normal * intoCollision;

                glm::vec3 slidePosition = newPosition + remainingStep;
                if (!checkCollision(slidePosition, normal, penetration)) {
                    newPosition = slidePosition;
                }
                break;
            }
        }

        // NEW: Only snap to ground if close enough and moving slowly
        if (!state.isInFluid && state.isGrounded && glm::length(state.velocity) < settings.collisionSnapThreshold) {
            glm::vec3 gp, gn;
            float gd = 0.0f;
           /* if (findGroundContact(gp, gn, gd) && gd > 0.001f && gd <= settings.collisionSnapThreshold * 0.5f) {
                glm::vec3 up = getMovementUpDirection();
                float snapAmount = gd * 0.3f;
                newPosition -= up * snapAmount;
            }*/
        }

        state.position = newPosition;
    }

    void CharacterController::updateGhost(float deltaTime, const glm::vec3 &moveInput, float swimVertical,
                                          bool sprintInput, bool crouchInput,
                                          const glm::vec3 &cameraForward, const glm::vec3 &cameraRight) {
        state.isGrounded = false;
        state.isSurfaceAdhered = false;
        state.isCrouching = false;
        state.isSprinting = sprintInput;
        state.isAirSlamming = false;
        state.airSlamAvailable = true;
        state.adhesionTimer = 0.0f;
        state.coyoteTime = 0.0f;
        state.jumpBuffer = 0.0f;
        state.isInFluid = false;
        state.immersedMaterial = 0;
        state.fluidDepth = 0.0f;
        state.hasWorldContact = false;
        state.currentContactMaterial = 0;
        state.currentContactType = 0;
        currentHeight = defaultHeight;

        glm::vec3 input = moveInput;
        if (crouchInput || swimVertical < -0.1f) {
            input.y = -1.0f;
        } else if (swimVertical > 0.1f) {
            input.y = 1.0f;
        }

        const float speed = sprintInput ? settings.sprintSpeed : settings.walkSpeed;
        state.velocity = calculateWishVelocity(input, cameraForward, cameraRight) * speed;
        state.position += state.velocity * deltaTime;

        updateOrientation(deltaTime);
    }

    void CharacterController::performAirSlam() {
        if (!state.isGrounded && state.airSlamAvailable && !state.isAirSlamming) {
            g_SoundManager.playSound(SoundID::Jump, 1.0f, 1.0f);
            state.isAirSlamming = true;
            state.airSlamAvailable = false;

            glm::vec3 down = settings.gravityDir;
            float velDown = glm::dot(state.velocity, down);

            if (velDown < settings.airSlamInitialVelocity) {
                state.velocity += down * (settings.airSlamInitialVelocity - velDown);
            }

            state.airSlamTimer = settings.airSlamDuration;
        }
    }

    // NEW: Update air slam state
    void CharacterController::updateAirSlam(float deltaTime) {
        if (state.isAirSlamming) {
            state.airSlamTimer -= deltaTime;

            // End air slam when timer expires or we hit ground
            if (state.airSlamTimer <= 0 || state.isGrounded) {
                state.isAirSlamming = false;

                // Apply impact effect when hitting ground during slam
                if (state.isGrounded && state.velocity.y < -settings.airSlamImpactThreshold) {
                    // Could add screen shake, particle effect, or damage here
                }
            }
        }
    }

    void CharacterController::update(float deltaTime, const glm::vec3 &moveInput,
                                     float swimVertical,  // NEW parameter
                                     bool jumpInput, bool sprintInput,
                                     bool crouchInput, const glm::vec2 &mouseDelta,
                                     const glm::vec3 &cameraForward, const glm::vec3 &cameraRight,
                                     bool airResetInput, bool ghostMode) {
        state.lastApproachSpeed = 0.0f;
        state.isGhost = ghostMode;
        if (state.isGhost) {
            updateGhost(deltaTime, moveInput, swimVertical, sprintInput, crouchInput,
                        cameraForward, cameraRight);
            return;
        }
        if (state.isGrounded && !state.isInFluid) {
            state.coyoteTime = settings.coyoteTimeDuration;
        } else {
            state.coyoteTime -= deltaTime;
        }

        if (jumpInput) {
            state.jumpBuffer = settings.jumpBufferDuration;
        } else {
            state.jumpBuffer = glm::max(0.0f, state.jumpBuffer - deltaTime);
        }

        if (airResetInput) {
            performAirSlam();
        }

        updateAirSlam(deltaTime);

        updateSurfaceAdhesion(deltaTime);

        bool wantsCrouch = crouchInput;
        if (wantsCrouch != state.isCrouching) {
            state.isCrouching = wantsCrouch;
            currentHeight = state.isCrouching ?
                            defaultHeight * settings.crouchHeightMultiplier : defaultHeight;
        }

        // Handle sprinting - can't sprint in fluid
        state.isSprinting = sprintInput && !state.isCrouching && state.isGrounded && !state.isInFluid;
        if(state.isSprinting)
        {
            g_SoundManager.playSound(SoundID::Run);
        }

        float targetSpeed;
        if (state.isInFluid) {
            targetSpeed = settings.fluidSwimSpeed;
        } else {
            targetSpeed = state.isCrouching ? settings.crouchSpeed :
                          (state.isSprinting ? settings.sprintSpeed : settings.walkSpeed);
        }

        glm::vec3 wishDir = calculateWishVelocity(moveInput, cameraForward, cameraRight);

        applyFriction(deltaTime);

        float accel;
        if (state.isInFluid) {
            accel = settings.fluidSwimAcceleration;
        } else {
            accel = state.isGrounded ? settings.acceleration :
                    settings.acceleration * settings.airControl;
        }
        accelerate(wishDir, targetSpeed, accel, deltaTime);

        if (state.isInFluid) {
            if (state.isCrouching) {
                float swimDownForce = settings.jumpForce * 0.2f;
                float velDown = glm::dot(state.velocity, settings.gravityDir);
                if (velDown < swimDownForce) {
                    state.velocity += settings.gravityDir * (swimDownForce - velDown);
                }
            }
            else if (swimVertical > 0.1f) {  // Space = swim up
                float swimUpForce = settings.jumpForce * 0.5f * swimVertical;
                float velUp = glm::dot(state.velocity, -settings.gravityDir);
                if (velUp < swimUpForce) {
                    state.velocity += -settings.gravityDir * (swimUpForce - velUp);
                }
                state.jumpBuffer = 0.0f;
            } else if (swimVertical < -0.1f) {  // Ctrl = swim down
                float swimDownForce = settings.jumpForce * 0.3f * (-swimVertical);
                float velDown = glm::dot(state.velocity, settings.gravityDir);
                if (velDown < swimDownForce) {
                    state.velocity += settings.gravityDir * (swimDownForce - velDown);
                }
            }
        } else if (!state.isAirSlamming && state.jumpBuffer > 0.0f && state.coyoteTime > 0.0f) {
            glm::vec3 up = getMovementUpDirection();
            float velUp = glm::dot(state.velocity, up);
            if (velUp < settings.jumpForce) {
                state.velocity += up * (settings.jumpForce - velUp);
            }
            g_SoundManager.playSound(SoundID::Jump, 1.0f, 1.0f);

            state.isGrounded = false;
            state.isSurfaceAdhered = false;
            state.jumpBuffer = 0.0f;
            state.coyoteTime = 0.0f;
            state.airSlamAvailable = true;
        }

        // Move character
        move(deltaTime);

        // Resolve collisions
        resolveCollisions();

        //enforceCameraClearance();

        updateOrientation(deltaTime);

        if (!state.isInFluid) {
            if (state.isSurfaceAdhered) {
                glm::vec3 gp, gn;
                float gd = 0.0f;

                if (!findGroundContact(gp, gn, gd)) {
                    state.isGrounded = false;
                    state.isSurfaceAdhered = false;
                    state.coyoteTime = settings.coyoteTimeDuration;
                } else {
                    beginSurfaceAdhesion(gp, gn, false);

                    state.currentContactPoint = gp;
                    state.currentContactNormal = gn;
                    state.currentContactMaterial = Game::sampleMaterialAtWorld(chunkManager, gp);
                    state.currentContactType = Game::sampleTypeAtWorld(chunkManager, gp);
                    state.hasWorldContact = true;
                }
            }else {
                float velDown = glm::dot(state.velocity, settings.gravityDir);

                if (checkIfGrounded() && velDown >= 0.0f) {
                    glm::vec3 gp, gn;
                    float gd = 0.0f;
                    if (findGroundContact(gp, gn, gd)) {
                        beginSurfaceAdhesion(gp, gn);

                        glm::vec3 up = glm::normalize(gn);
                        float velUp = glm::dot(state.velocity, up);
                        if (velUp < 0.0f) {
                            state.velocity -= up * velUp;
                        }
                    }
                }
            }
        } else {
            state.isGrounded = false;
            state.isSurfaceAdhered = false;
        }
        glm::vec3 velDir = getVelocity();
        float vel = glm::sqrt(velDir.x*velDir.x+velDir.y*velDir.y+velDir.z*velDir.z);
        if(vel>100.0f)
        {
            g_SoundManager.playSound(SoundID::Velocity);
        }
    }

    bool CharacterController::checkPhysicsBodyCollision(
            const glm::vec3 &testPosition,
            glm::vec3 &outNormal,
            float &outPenetration,
            VoxelPhysicsBody **outBody
    ) const {
        if (state.isGhost || !physicsManager) return false;

        glm::vec3 up = getMovementUpDirection();
        float halfSegment = glm::max(0.0f, (currentHeight * 0.5f) - radius);
        glm::vec3 p0 = testPosition - up * halfSegment;
        glm::vec3 p1 = testPosition + up * halfSegment;
        float capR = radius;

        bool hitAny = false;
        float bestPen = 0.0f;
        glm::vec3 bestNormal(0, 1, 0);
        VoxelPhysicsBody *bestBody = nullptr;

        const auto &bodies = physicsManager->getBodies();
        for (const auto &upBody : bodies) {
            VoxelPhysicsBody *body = upBody.get();
            if (!body || !body->active || body->isAnchor || body->fluid) continue;

            float sumR = capR + body->radius;

            glm::vec3 b0 = body->prevPosition;
            glm::vec3 b1 = body->position;

            if (!std::isfinite(b0.x) || !std::isfinite(b0.y) || !std::isfinite(b0.z)) {
                b0 = body->position;
            }

            if (body->useAxisProbes) {   // spear: thin capsule along the shaft
                const glm::vec3 half = body->probeAxis * (body->probeLength * 0.5f);
                b0 = body->position - half;
                b1 = body->position + half;
                sumR = capR + body->probeRadius * 0.5f;
            }

            glm::vec3 cpPlayer, cpBody;
            float dist = closestPointsSegmentSegment(p0, p1, b0, b1, cpPlayer, cpBody);

            if (dist < sumR) {
                hitAny = true;

                float pen = sumR - dist;

                glm::vec3 n;
                glm::vec3 dir = (cpPlayer - cpBody);
                float len = glm::length(dir);
                if (len > 1e-6f) n = dir / len;
                else n = glm::vec3(0, 1, 0);

                if (pen > bestPen) {
                    bestPen = pen;
                    bestNormal = n;
                    bestBody = body;
                }
            }
        }

        if (!hitAny) return false;

        outNormal = glm::normalize(bestNormal);
        outPenetration = bestPen;
        if (outBody) *outBody = bestBody;
        return true;
    }

    void CharacterController::setGravityDirection(const glm::vec3& g)
    {
        if (glm::length(g) < 1e-6f) return;
        settings.gravityDir = glm::normalize(g);
    }

    void CharacterController::setGravityIntensity(float intensity)
    {
        settings.gravity = glm::clamp(intensity,settings.gravityMinIntensity,settings.gravityMaxIntensity);
    }

    glm::vec3 CharacterController::getMovementUpDirection() const
    {
        if (state.isSurfaceAdhered && glm::length(state.adheredNormal) > 1e-6f) {
            return glm::normalize(state.adheredNormal);
        }

        if (glm::length(settings.gravityDir) > 1e-6f) {
            return -glm::normalize(settings.gravityDir);
        }

        return glm::vec3(0.0f, 1.0f, 0.0f);
    }

    glm::vec3 CharacterController::getUpDirection() const
    {
        if (glm::length(state.currentUp) > 1e-6f) {
            return glm::normalize(state.currentUp);
        }
        return getMovementUpDirection();
    }


    bool CharacterController::findGroundContact(glm::vec3& outPoint, glm::vec3& outNormal, float& outDistance) const {
        if (!chunkManager) return false;

        const glm::vec3 up = getMovementUpDirection();
        const float halfSegment = glm::max(0.0f, (currentHeight * 0.5f) - radius);
        const float maxGap = glm::min(settings.adhesionSnapDistance * VOXEL_SIZE, 3.0f * VOXEL_SIZE);

        float distance = 0.0f;
        if (!voxelcollision::support(solidField(chunkManager), VOXEL_SIZE,
                                     state.position - up * halfSegment, radius + maxGap,
                                     up, settings.minGroundNormalDot, outPoint, outNormal, distance)) {
            return false;
        }
        outDistance = glm::max(0.0f, distance - radius);   // gap under the feet
        return true;
    }

    void CharacterController::checkGroundSample(const glm::vec3& samplePos, float depth,
                                                const glm::vec3& up, float& bestDist,
                                                glm::vec3& bestPoint, glm::vec3& bestNormal,
                                                bool& found) const {
        float sdf = sampleDensityAtWorld(chunkManager, samplePos);

        float distToSurface = sdf - radius;

        if (distToSurface >= -VOXEL_SIZE * 0.25f && distToSurface <= VOXEL_SIZE * 0.35f) {
            glm::vec3 n = sampleNormalAtWorld(chunkManager, samplePos);

            if (glm::dot(n, up) >= settings.minGroundNormalDot) {
                float surfaceError = std::abs(distToSurface);
                float bestSurfaceError = found
                                         ? std::abs(sampleDensityAtWorld(chunkManager, bestPoint) - radius)
                                         : std::numeric_limits<float>::infinity();

                if (!found || surfaceError < bestSurfaceError ||
                    (surfaceError == bestSurfaceError && depth < bestDist)) {
                    bestDist = depth;
                    bestPoint = samplePos;
                    bestNormal = n;
                    found = true;
                }
            }
        }
    }

    bool CharacterController::shouldLandOnContact(const glm::vec3& contactNormal, float approachSpeed) const {
        glm::vec3 n = glm::normalize(contactNormal);

        if (approachSpeed < settings.landingMinApproachSpeed) {
            return false;
        }

        if (state.isSurfaceAdhered) {
            glm::vec3 currentUp = getUpDirection();
            if (glm::dot(n, currentUp) < -0.6f) {
                return false;
            }
        }
        g_SoundManager.playSound(SoundID::Land, 1.0f, 1.0f);

        return true;
    }

    void CharacterController::beginSurfaceAdhesion(const glm::vec3& contactPoint,
                                                   const glm::vec3& contactNormal,
                                                   bool resetTimer) {
        glm::vec3 rawNormal = glm::normalize(contactNormal);

        glm::vec3 n = sampleSmoothedSurfaceUp(contactPoint);
        if (glm::dot(n, rawNormal) < 0.0f) n = -n;

        state.isGrounded = true;
        state.isSurfaceAdhered = true;
        state.adheredNormal = n;
        state.lastGroundPoint = contactPoint;

        if (resetTimer) {
            state.adhesionTimer = settings.adhesionDuration;
        }

        state.coyoteTime = settings.coyoteTimeDuration;
        state.airSlamAvailable = true;

        settings.gravityDir = -n;
        //state.currentUp = n;

        float vn = glm::dot(state.velocity, n);
        if (vn < 0.0f) {
            state.velocity -= n * vn;
        }
    }

    void CharacterController::updateSurfaceAdhesion(float deltaTime) {
        if (!state.isSurfaceAdhered) return;

        state.adhesionTimer -= deltaTime;

        glm::vec3 gp, gn;
        float gd = 0.0f;
        bool hasNearbyGround = findGroundContact(gp, gn, gd);

        if (hasNearbyGround) {
            glm::vec3 rawNormal = glm::normalize(gn);
            glm::vec3 smoothedNormal = sampleSmoothedSurfaceUp(gp);
            if (glm::dot(smoothedNormal, rawNormal) < 0.0f) smoothedNormal = -smoothedNormal;

            state.lastGroundPoint = gp;
            state.adheredNormal = smoothedNormal;
            state.isGrounded = true;

            // Refresh adhesion timer while we have valid nearby support.
            state.adhesionTimer = settings.adhesionDuration;
            settings.gravityDir = -state.adheredNormal;

            // NEW: Gentle ground following - don't snap aggressively
            if (gd > 0.001f && gd <= settings.adhesionSnapDistance * 0.3f) {
                glm::vec3 down = -state.adheredNormal;
                float followStrength = 0.1f; // Gentle following
                state.position += down * gd * followStrength;
            }
        } else {
            float distFromAnchor = glm::length(state.position - state.lastGroundPoint);
            if (distFromAnchor > settings.adhesionMaxDistance || state.adhesionTimer <= 0.0f) {
                state.isSurfaceAdhered = false;
                state.isGrounded = false;
                return;
            }
        }

        glm::vec3 surfaceNormal = glm::normalize(state.adheredNormal);
        glm::vec3 down = -surfaceNormal;

        // NEW: Gentle adhesion pull
        float adhesionStrength = settings.adhesionAcceleration * 0.15f;
        state.velocity += down * adhesionStrength * deltaTime;

        // NEW: Only cancel velocity that would pull away from surface
        float velNormal = glm::dot(state.velocity, surfaceNormal);
        if (velNormal > 0.2f) {  // Only if significantly moving away
            state.velocity -= surfaceNormal * velNormal * 0.7f;  // Cancel most of it
        }
    }

    void CharacterController::updateOrientation(float deltaTime) {
        glm::vec3 targetUp;

        if (state.isSurfaceAdhered) {
            targetUp = sampleSmoothedSurfaceUp(state.lastGroundPoint);
        } else {
            targetUp = glm::normalize(-settings.gravityDir);
        }

        // Don't let target up be zero
        if (glm::length(targetUp) < 0.001f) {
            targetUp = glm::vec3(0.0f, 1.0f, 0.0f);
        }
        targetUp = glm::normalize(targetUp);

        glm::vec3 curUp = glm::normalize(state.currentUp);

        // If current up is near zero, initialize it
        if (glm::length(curUp) < 0.001f) {
            state.currentUp = targetUp;
            return;
        }

        // Calculate angle between current and target
        float dot = glm::clamp(glm::dot(curUp, targetUp), -1.0f, 1.0f);
        float angleDiff = std::acos(dot);

        // If angle is tiny, snap to target
        if (angleDiff < glm::radians(0.1f)) {
            state.currentUp = targetUp;
            return;
        }

        // Calculate rotation direction (axis)
        glm::vec3 rotationAxis = glm::cross(curUp, targetUp);
        if (glm::length(rotationAxis) < 0.001f) {
            // Vectors are opposite - use a perpendicular axis
            glm::vec3 up = glm::abs(curUp.y) < 0.99f ? glm::vec3(0,1,0) : glm::vec3(1,0,0);
            rotationAxis = glm::normalize(glm::cross(curUp, up));
            angleDiff = glm::radians(180.0f);
        } else {
            rotationAxis = glm::normalize(rotationAxis);
        }

        // Cap the rotation per frame to prevent snapping
        float maxAngleRad = glm::radians(settings.orientationMaxAnglePerFrame);
        float speed = settings.upLerpSpeed;

        // Adaptive speed based on distance to target
        float speedMultiplier = 1.0f - glm::exp(-angleDiff * 1.5f);
        float effectiveSpeed = speed * (0.3f + 0.7f * speedMultiplier);

        // Calculate how much to rotate this frame
        float targetAngle = angleDiff * effectiveSpeed * deltaTime;

        // Cap the rotation
        float rotationAngle = glm::min(targetAngle, maxAngleRad);

        // If we're very close, just snap to target
        if (rotationAngle > angleDiff * 0.95f) {
            state.currentUp = targetUp;
            return;
        }

        // Apply rotation
        glm::quat rotation = glm::angleAxis(rotationAngle, rotationAxis);
        glm::vec3 newUp = glm::normalize(rotation * curUp);

        // Ensure we don't flip
        if (glm::dot(newUp, targetUp) < 0) {
            // If we would flip, just snap to target
            state.currentUp = targetUp;
            return;
        }

        state.currentUp = newUp;
    }

    bool CharacterController::depenetrateSphere(glm::vec3& center, float sphereRadius, int maxIterations) const {
        if (!chunkManager) return false;

        bool movedAny = false;
        const float skin = VOXEL_SIZE * 0.02f;
        const float maxPushPerIter = VOXEL_SIZE * 0.75f;

        for (int i = 0; i < maxIterations; ++i) {
            // Skip if in fluid
            if (isPointInFluid(chunkManager, center)) break;

            float sdf = sampleDensityAtWorld(chunkManager, center);
            float pen = sdf - sphereRadius;

            if (pen <= skin) break;

            glm::vec3 n = sampleNormalAtWorld(chunkManager, center);
            float nLen = glm::length(n);
            if (nLen < 1e-6f) n = getUpDirection();
            else n /= nLen;

            float push = glm::min(pen + skin, maxPushPerIter);
            center += n * push;
            movedAny = true;
        }

        return movedAny;
    }
    void CharacterController::enforceCameraClearance() {
        glm::vec3 up = getUpDirection();
        float eyeOffset = getEyeHeight();
        const float eyeRadius = glm::max(VOXEL_SIZE * 0.12f, radius * 0.35f);

        glm::vec3 eye = state.position + up * eyeOffset;
        resolveCameraCollision(eye, eyeRadius);
    }
    bool CharacterController::checkCameraCollision(glm::vec3& cameraPos, float eyeRadius,
                                                   glm::vec3& outNormal, float& outPenetration) const {
        if (state.isGhost || !chunkManager) return false;

        const float clearance = glm::max(eyeRadius, 1.2f);   // keeps the near plane outside walls
        glm::vec3 normal = getUpDirection();
        float depth = 0.0f;
        if (!voxelcollision::capsuleContact(solidField(chunkManager), VOXEL_SIZE, cameraPos, cameraPos,
                                            clearance, getUpDirection(), normal, depth)) {
            return false;
        }
        outNormal = normal;
        outPenetration = depth;
        return true;
    }

    void CharacterController::resolveCameraCollision(glm::vec3& cameraPos, float eyeRadius) const {
        if (state.isGhost || !chunkManager) return;

        // Sweep from the body centre, which is always on the free side of a wall
        const glm::vec3 start = state.position;
        const glm::vec3 delta = cameraPos - start;
        const int steps = glm::clamp(static_cast<int>(std::ceil(glm::length(delta) / 0.5f)), 1, 24);
        const glm::vec3 increment = delta / static_cast<float>(steps);

        glm::vec3 current = start;
        for (int s = 0; s < steps; ++s) {
            glm::vec3 next = current + increment;
            for (int i = 0; i < 4; ++i) {
                glm::vec3 normal;
                float depth = 0.0f;
                if (!checkCameraCollision(next, eyeRadius, normal, depth)) break;
                next += normal * (depth + 0.01f);
            }
            // never step through to the far side
            if (voxelcollision::isInside(solidField(chunkManager), VOXEL_SIZE, next)) break;
            current = next;
        }
        cameraPos = current;
    }

    void CharacterController::enforceCameraClearanceAggressive() {
        glm::vec3 up = getUpDirection();
        float eyeOffset = getEyeHeight();

        const float eyeRadius = glm::max(VOXEL_SIZE * 0.12f, radius * 0.35f);
        glm::vec3 eye = state.position + up * eyeOffset;

        // Check if camera is deeply inside geometry
        float sdf = sampleDensityAtWorld(chunkManager, eye);

        // Don't push out of fluid
        if (isPointInFluid(chunkManager, eye)) return;

        if (sdf > eyeRadius * 0.8f) {
            // Deep penetration - push camera and character
            glm::vec3 normal = sampleNormalAtWorld(chunkManager, eye);
            float penetration = sdf - eyeRadius;

            // Push camera
            eye += normal * (penetration + VOXEL_SIZE * 0.05f);

            // Also push character to maintain relationship
            glm::vec3 newPos = eye - up * eyeOffset;

            // Only push character if it's safe
            float charSdf = sampleDensityAtWorld(chunkManager, newPos);
            bool charInFluid = isPointInFluid(chunkManager, newPos);
            if (charSdf < radius * 0.5f || charInFluid) {
                state.position = newPos;
            } else {
                // Partial push
                state.position += (newPos - state.position) * 0.2f;
            }
        }
    }
    bool CharacterController::isPointInFluid(FixedGridChunkManager* chunkManager, const glm::vec3& worldPos) const {
        if (!chunkManager) return false;
        return sampleFluidDensityAtWorld(chunkManager, worldPos) >= 0.0f;
    }

    float CharacterController::getFluidDensityAtWorld(FixedGridChunkManager* chunkManager, const glm::vec3& worldPos) const {
        if (!chunkManager) return 0.0f;
        float d = sampleFluidDensityAtWorld(chunkManager, worldPos);
        return d >= 0.0f ? d : 0.0f;
    }
    // Get fluid surface normal at a point (uses gradient of fluid density)
    glm::vec3 CharacterController::getFluidNormalAtWorld(FixedGridChunkManager* chunkManager, const glm::vec3& worldPos) const {
        const float e = VOXEL_SIZE * 0.5f;
        float dx = getFluidDensityAtWorld(chunkManager, worldPos + glm::vec3(e, 0, 0)) -
                   getFluidDensityAtWorld(chunkManager, worldPos - glm::vec3(e, 0, 0));
        float dy = getFluidDensityAtWorld(chunkManager, worldPos + glm::vec3(0, e, 0)) -
                   getFluidDensityAtWorld(chunkManager, worldPos - glm::vec3(0, e, 0));
        float dz = getFluidDensityAtWorld(chunkManager, worldPos + glm::vec3(0, 0, e)) -
                   getFluidDensityAtWorld(chunkManager, worldPos - glm::vec3(0, 0, e));
        glm::vec3 grad(dx, dy, dz);
        float len = glm::length(grad);
        if (len < 1e-6f) return glm::vec3(0.0f, 1.0f, 0.0f);
        return -glm::normalize(grad); // Points toward fluid interior
    }

    glm::vec3 CharacterController::sampleSmoothedSurfaceUp(const glm::vec3& worldPos) const
    {
        glm::vec3 normal;
        if (!voxelcollision::averageNormal(solidField(chunkManager), VOXEL_SIZE, worldPos,
                                           VOXEL_SIZE, normal)) {
            return glm::normalize(state.currentUp);
        }
        return normal;
    }

    void CharacterController::applyPullVelocity(const glm::vec3 &deltaVelocity) {
        state.velocity += deltaVelocity;
        state.isGrounded = false;
        state.isSurfaceAdhered = false;
        state.adhesionTimer = 0.0f;
        state.coyoteTime = 0.0f;
    }
}