//
// All Rights Reserved by Lauro Schmeiser
//

#include <cstdint>
#include <deque>
#include <unordered_set>
#include "spellCastAsync.h"
#include "SpellDefinition.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <tracy/Tracy.hpp>

namespace gl3 {

    // Casts wait here in order (guarded by mtx). One SpellCastAsync exists at a time.
    // Each request holds a world snapshot, so it also remembers what earlier jobs used up.
    struct WaitingCast {
        SpellCastRequest request;
        std::unordered_set<int64_t> used;
    };
    static std::deque<WaitingCast> waiting;
    static std::unordered_set<int64_t> jobExclusions;   // for the job being run
    static std::vector<int64_t> jobConsumed;            // worker thread only

    static int64_t voxelKey(const glm::vec3& p) {
        const auto part = [](float v) { return static_cast<int64_t>(std::llround(v / VOXEL_SIZE)) & 0x1FFFFF; };
        return (part(p.x) << 42) | (part(p.y) << 21) | part(p.z);
    }


    static inline int clampi(int v, int lo, int hi) { return std::max(lo, std::min(hi, v)); }

    SpellCastAsync::SpellCastAsync()
    {
        worker = std::thread([this] { workerLoop(); });
    }

    SpellCastAsync::~SpellCastAsync()
    {
        stop();
    }

    void SpellCastAsync::stop()
    {
        {
            std::lock_guard<std::mutex> lk(mtx);
            shouldStop = true;
            waiting.clear();
            cv.notify_all();
        }
        if (worker.joinable())
            worker.join();
    }

    void SpellCastAsync::enqueueOrReplaceQueued(SpellCastRequest req)
    {
        ZoneScopedN("SpellCastAsync::enqueueOrReplaceQueued");
        std::lock_guard<std::mutex> lk(mtx);

        if (!inFlight.has_value())
        {
            jobExclusions.clear();
            inFlight = std::move(req);
            cv.notify_all();
            return;
        }

        const bool child = !req.formations.empty() && req.formations.front().childCast;
        if (waiting.size() < (child ? 32u : 8u)) waiting.push_back({std::move(req), {}});
        else std::cerr << "Spell cast dropped: queue is full\n";
        cv.notify_all();
    }

    bool SpellCastAsync::tryPopCompleted(SpellCastResult& out)
    {
        ZoneScopedN("SpellCastAsync::tryPopCompleted");
        std::lock_guard<std::mutex> lk(mtx);
        if (completed.empty()) return false;

        out = std::move(completed.front());
        completed.erase(completed.begin());
        return true;
    }

    void SpellCastAsync::workerLoop()
    {
        tracy::SetThreadName("SpellCastWorker");

        for (;;)
        {
            ZoneScopedN("SpellCastWorker::Loop");

            SpellCastRequest job;

            {
                ZoneScopedN("SpellCastWorker::WaitForJob");

                std::unique_lock<std::mutex> lk(mtx);
                cv.wait(lk, [&] { return shouldStop || inFlight.has_value(); });

                if (shouldStop) return;

                job = std::move(*inFlight);
            }

            SpellCastResult result;
            {
                ZoneScopedN("SpellCastWorker::runJob");
                result = runJob(job);
            }
            {
                ZoneScopedN("SpellCastWorker::PublishResult");
                std::lock_guard<std::mutex> lk(mtx);
                completed.push_back(std::move(result));

                for (WaitingCast& next : waiting) next.used.insert(jobConsumed.begin(), jobConsumed.end());

                if (!waiting.empty())
                {
                    jobExclusions = std::move(waiting.front().used);
                    inFlight = std::move(waiting.front().request);
                    waiting.pop_front();
                }
                else
                {
                    inFlight.reset();
                }

                cv.notify_all();
            }
        }
    }

    static inline size_t linearIndex(int x, int y, int z)
    {
        const int dim = CHUNK_SIZE + 1;
        return (size_t)x + (size_t)y * dim + (size_t)z * dim * dim;
    }

    SpellCastResult SpellCastAsync::runJob(const SpellCastRequest& req)
    {
        ZoneScopedN("SpellCastAsync::runJob");

        SpellCastResult out;
        out.ok = false;
        jobConsumed.clear();

        const float radiusSq = req.searchRadius * req.searchRadius;

        const float costScale = glm::clamp(
                req.materialCostScale,
                0.05f,
                1.0f
        );

        int maxVoxels = spellVoxelCost(req.baseFormationParams, costScale);
        maxVoxels = std::min(6000, maxVoxels * std::max(1, req.voxelBudgetMultiplier));

        const std::size_t copyCount =
                std::max<std::size_t>(1, req.formations.size());

        maxVoxels = std::max(maxVoxels, static_cast<int>(2 * copyCount * req.minVisualVoxelsPerCopy));

        struct Candidate
        {
            glm::vec3 worldPos;
            glm::vec3 color;
            ChunkCoord chunkCoord;
            glm::ivec3 localPos;
            float distSq;
            uint8_t type;
        };

        std::vector<Candidate> candidates;
        candidates.reserve((size_t)maxVoxels * 2);

        int typeCounts[8] = {0};

        const int kMinVoxelsToCast = std::max(3, static_cast<int>(2 * copyCount * req.minVisualVoxelsPerCopy));

        std::optional<uint64_t> resolvedMaterial;
        if (req.hasTargetMaterial) {
            resolvedMaterial = req.targetMaterial;
        } else {
            std::unordered_set<uint64_t> excluded(
                    req.excludedMaterials.begin(),
                    req.excludedMaterials.end()
            );
            std::unordered_map<uint64_t, int> materialCounts;

            ZoneScopedN("SpellCastAsync::runJob::ResolveMaterial");

            for (const auto& cs : req.chunks)
            {
                const glm::vec3 chunkMin = cs.chunkMinWorld;
                const glm::vec3 chunkCenter = chunkMin + glm::vec3(CHUNK_SIZE * 0.5f) * VOXEL_SIZE;

                float distToChunkCenter = glm::distance(chunkCenter, req.center);
                float maxChunkDist = std::sqrt(3.0f) * (CHUNK_SIZE * VOXEL_SIZE * 0.5f);
                if (distToChunkCenter > req.searchRadius + maxChunkDist) continue;

                int startX = std::max(0, (int)((req.center.x - req.searchRadius - chunkMin.x) / VOXEL_SIZE));
                int endX   = std::min(CHUNK_SIZE, (int)((req.center.x + req.searchRadius - chunkMin.x) / VOXEL_SIZE) + 1);
                int startY = std::max(0, (int)((req.center.y - req.searchRadius - chunkMin.y) / VOXEL_SIZE));
                int endY   = std::min(CHUNK_SIZE, (int)((req.center.y + req.searchRadius - chunkMin.y) / VOXEL_SIZE) + 1);
                int startZ = std::max(0, (int)((req.center.z - req.searchRadius - chunkMin.z) / VOXEL_SIZE));
                int endZ   = std::min(CHUNK_SIZE, (int)((req.center.z + req.searchRadius - chunkMin.z) / VOXEL_SIZE) + 1);

                for (int x = startX; x <= endX && !resolvedMaterial.has_value(); ++x)
                    for (int y = startY; y <= endY && !resolvedMaterial.has_value(); ++y)
                        for (int z = startZ; z <= endZ && !resolvedMaterial.has_value(); ++z)
                        {
                            const Voxel& v = cs.voxelsLinear[linearIndex(x,y,z)];
                            if (!v.isSolid()) continue;
                            if (req.preserveFormation &&
                                (v.density < 0.0f || v.material >= 20)) {
                                continue;
                            }
                            if (excluded.find(v.material) != excluded.end()) continue;
                            if (!(req.allowedTypeMask & (1u << v.type))) continue;

                            glm::vec3 worldPos = chunkMin + glm::vec3((float)x, (float)y, (float)z) * VOXEL_SIZE;
                            glm::vec3 diff = worldPos - req.center;
                            float d2 = glm::dot(diff, diff);
                            if (d2 > radiusSq) continue;
                            if (jobExclusions.count(voxelKey(worldPos))) continue;

                            int& count = materialCounts[v.material];
                            ++count;

                            if (count >= kMinVoxelsToCast) {
                                resolvedMaterial = v.material;
                            }
                        }
            }

            if (!resolvedMaterial.has_value()) {
                out.debugMsg = "No eligible material found with enough voxels to cast";
                return out;
            }
        }

        // -------------------------------
        // 1) Scan candidates (snapshot)
        // -------------------------------
        {
            ZoneScopedN("SpellCastAsync::runJob::ScanCandidates");

            for (const auto& cs : req.chunks)
            {
                const glm::vec3 chunkMin = cs.chunkMinWorld;
                const glm::vec3 chunkCenter = chunkMin + glm::vec3(CHUNK_SIZE * 0.5f) * VOXEL_SIZE;

                float distToChunkCenter = glm::distance(chunkCenter, req.center);
                float maxChunkDist = std::sqrt(3.0f) * (CHUNK_SIZE * VOXEL_SIZE * 0.5f);
                if (distToChunkCenter > req.searchRadius + maxChunkDist) continue;

                int startX = std::max(0, (int)((req.center.x - req.searchRadius - chunkMin.x) / VOXEL_SIZE));
                int endX   = std::min(CHUNK_SIZE, (int)((req.center.x + req.searchRadius - chunkMin.x) / VOXEL_SIZE) + 1);
                int startY = std::max(0, (int)((req.center.y - req.searchRadius - chunkMin.y) / VOXEL_SIZE));
                int endY   = std::min(CHUNK_SIZE, (int)((req.center.y + req.searchRadius - chunkMin.y) / VOXEL_SIZE) + 1);
                int startZ = std::max(0, (int)((req.center.z - req.searchRadius - chunkMin.z) / VOXEL_SIZE));
                int endZ   = std::min(CHUNK_SIZE, (int)((req.center.z + req.searchRadius - chunkMin.z) / VOXEL_SIZE) + 1);

                for (int x = startX; x <= endX; ++x)
                    for (int y = startY; y <= endY; ++y)
                        for (int z = startZ; z <= endZ; ++z)
                        {
                            const Voxel& v = cs.voxelsLinear[linearIndex(x,y,z)];
                            if (!v.isSolid()) continue;
                            if (req.preserveFormation &&
                                (v.density < 0.0f || v.material >= 20)) {
                                continue;
                            }
                            if (v.material != resolvedMaterial) continue;
                            if (!(req.allowedTypeMask & (1u << v.type))) continue;

                            glm::vec3 worldPos = chunkMin + glm::vec3((float)x, (float)y, (float)z) * VOXEL_SIZE;
                            glm::vec3 diff = worldPos - req.center;
                            float d2 = glm::dot(diff, diff);
                            if (d2 > radiusSq) continue;
                            if (jobExclusions.count(voxelKey(worldPos))) continue;

                            candidates.push_back({
                                                         worldPos,
                                                         v.color,
                                                         cs.coord,
                                                         glm::ivec3(x,y,z),
                                                         d2,
                                                         v.type
                                                 });

                            if (v.type < 8) typeCounts[v.type]++;
                        }
            }
        }

        if (candidates.empty())
            {
                out.debugMsg = "No eligible solid voxels found for requested material " +
                        std::to_string(*resolvedMaterial) + " within the spell search radius";
                        return out;
            }

        // -------------------------------
        // 2) Sort / trim / dominant type
        // -------------------------------
        uint8_t dominantType = 1;
        {
            ZoneScopedN("SpellCastAsync::runJob::SortAndTrim");

            std::sort(candidates.begin(), candidates.end(),
                      [](const Candidate& a, const Candidate& b){ return a.distSq < b.distSq; });

            if ((int)candidates.size() > maxVoxels)
                candidates.resize((size_t)maxVoxels);

            if (candidates.size() < 2 * copyCount * req.minVisualVoxelsPerCopy) {
                out.debugMsg = "Not enough eligible voxels for all multicast copies";
                return out;
            }

            // Dominant type from selected set
            std::memset(typeCounts, 0, sizeof(typeCounts));
            for (auto& c : candidates)
                if (c.type < 8) typeCounts[c.type]++;

            int maxCount = 0;
            for (int i = 0; i < 8; ++i)
            {
                if (typeCounts[i] > maxCount)
                {
                    maxCount = typeCounts[i];
                    dominantType = (uint8_t)i;
                }
            }
        }

        // -------------------------------
        // 3) Build visual voxels + avgColor
        // -------------------------------
        std::vector<AnimatedVoxel> visual;
        glm::vec3 avgColor(0.0f);
        {
            ZoneScopedN("SpellCastAsync::runJob::BuildVisualVoxels");
            // Cubes on screen are capped; the rest of the cost is only removed from the world
            const std::size_t visualSize = std::min<std::size_t>(candidates.size() / 2, 800);
            visual.reserve(visualSize);

            for (size_t i = 0; i < visualSize; ++i)
            {
                AnimatedVoxel av;
                Candidate c= candidates.at(i);
                av.currentPos = c.worldPos;
                av.originalVoxelPos = c.worldPos;
                av.color = c.color;
                av.normal = glm::vec3(0,1,0);
                av.isAnimating = true;
                av.hasArrived = false;
                av.animationSpeed = (glm::pow(req.strength,2)/glm::sqrt(req.baseFormationParams.radius))*2;
                av.animationSpeed=glm::min(av.animationSpeed,9.5f);
                av.animationSpeed=glm::max(av.animationSpeed,9.5f);
                visual.push_back(av);

                avgColor += av.color;
            }

            if (!visual.empty())
                avgColor /= (float)visual.size();
        }

        // -------------------------------
        // 4) Adjust formation + set targets
        // -------------------------------
        FormationParams adjusted = req.baseFormationParams;
        {
            ZoneScopedN("SpellCastAsync::runJob::AdjustFormationAndTargets");

            const float voxelVolumeWorld = VOXEL_SIZE * VOXEL_SIZE * VOXEL_SIZE;
            // Paying more must not inflate the shape, so sizing keeps the old ceiling
            const std::size_t sizingCount = std::min<std::size_t>(
                    visual.size(), 250u * std::max(1, req.voxelBudgetMultiplier));
            float desiredVolumeWorld = (float)sizingCount * voxelVolumeWorld / costScale;

            const float packingEfficiency = 0.3f;

            constexpr float PI = 3.14159265358979323846f;
            const float minWorldDim = VOXEL_SIZE * 0.15f;

            if (!req.preserveFormation) {
                switch (adjusted.type) {
                    case FormationType::SPHERE: {
                        /*float computedRadius = std::cbrt((3.0f / (4.0f * PI)) * ((desiredVolumeWorld/2) / packingEfficiency));
                        float maxRadius = std::max(minWorldDim, adjusted.radius * 0.75f);
                        float minRadius = minWorldDim;
                        adjusted.radius = std::max(minRadius, std::min(computedRadius, maxRadius));*/
                        float computedRadius = std::cbrt(
                                (3.0f / (4.0f * PI)) * (desiredVolumeWorld / packingEfficiency));
                        float minRadius = minWorldDim;

                        // preserve requested size as an upper target, but don't shrink it unnecessarily
                        adjusted.radius = std::max(adjusted.radius, std::max(minRadius, computedRadius));
                        break;
                    }
                    case FormationType::PLATFORM: {
                        float area = desiredVolumeWorld / (adjusted.sizeY * packingEfficiency);
                        float side = std::sqrt(std::max(0.0f, area));
                        adjusted.sizeX = std::max(side, minWorldDim);
                        adjusted.sizeZ = std::max(side, minWorldDim);
                        break;
                    }
                    case FormationType::WALL: {
                        float area = desiredVolumeWorld / (adjusted.sizeZ * packingEfficiency) * 40.0f;
                        float side = std::sqrt(std::max(0.0f, area));
                        adjusted.sizeX = std::max(side, minWorldDim);
                        adjusted.sizeY = std::max(adjusted.sizeX * 0.75f, minWorldDim);
                        break;
                    }
                    case FormationType::CUBE: {
                        float side = std::cbrt(std::max(0.0f, desiredVolumeWorld / packingEfficiency));
                        adjusted.sizeX = adjusted.sizeY = adjusted.sizeZ = std::max(side, minWorldDim);
                        break;
                    }
                    case FormationType::CYLINDER: {
                        float computedRadius = std::cbrt(
                                (2.0f / (3.0f * PI)) * (desiredVolumeWorld / packingEfficiency));
                        adjusted.radius = std::max(computedRadius, minWorldDim);
                        adjusted.sizeY = std::max(adjusted.radius * 2.0f, minWorldDim);
                        break;
                    }
                    default:
                        break;
                }
            }

            if (!req.preserveFormation && dominantType == 3u) {
                adjusted.radius *= 2.0f;
            }

            adjusted.center = req.center;

            for (size_t i = 0; i < visual.size(); ++i)
            {
                const std::size_t copy = i % copyCount;
                const std::size_t sampleIndex = i / copyCount;
                const std::size_t sampleCount =
                        (visual.size() + copyCount - 1 - copy) / copyCount;

                const FormationParams& target = req.formations.empty()
                                                ? adjusted
                                                : req.formations[copy];

                switch (target.type) {
                    case FormationType::SPHERE:
                        visual[i].targetPos = distSphere(sampleIndex, sampleCount, target);
                        break;

                    case FormationType::HOLLOW_SPHERE:
                        visual[i].targetPos = distHollowSphere(sampleIndex, sampleCount, target);
                        break;

                    case FormationType::PLATFORM:
                        visual[i].targetPos = distPlatform(sampleIndex, sampleCount, target);
                        break;

                    case FormationType::WALL:
                        visual[i].targetPos = distWall(sampleIndex, sampleCount, target);
                        break;

                    case FormationType::CUBE:
                        visual[i].targetPos = distCubeSurface(sampleIndex, sampleCount, target);
                        break;

                    case FormationType::CYLINDER:
                        visual[i].targetPos = distCylinder(sampleIndex, sampleCount, target);
                        break;

                    case FormationType::PYRAMID:
                        visual[i].targetPos = distPyramid(sampleIndex, sampleCount, target);
                        break;

                    case FormationType::SPEAR:
                        visual[i].targetPos = distSpear(sampleIndex, sampleCount, target);
                        break;

                    case FormationType::CUSTOM_SDF:
                    default:
                        visual[i].targetPos = distSphere(sampleIndex, sampleCount, target);
                        break;
                }

                visual[i].animationSpeed = (glm::pow(req.strength,2)/glm::sqrt(req.baseFormationParams.radius))*2;
                visual[i].animationSpeed=glm::min(visual[i].animationSpeed,9.5f);
                visual[i].animationSpeed=glm::max(visual[i].animationSpeed,7.5f);            }
        }

        // -------------------------------
        // 5) Build stamps + output spell
        // -------------------------------
        std::vector<CraterStampBatch::Stamp> stamps;
        std::vector<ChunkCoord> touched;
        {
            ZoneScopedN("SpellCastAsync::runJob::BuildStampsAndSpell");

            stamps.reserve(visual.size());
            touched.reserve(visual.size());

            // One crater stamp covers its neighbours. Past 500 voxels, use one per
            // 2x2x2 block to keep the main thread cheap.
            std::unordered_set<int64_t> stampedBlocks;
            for (std::size_t i = 0; i < candidates.size(); ++i)
            {
                const auto& c = candidates[i];
                jobConsumed.push_back(voxelKey(c.worldPos));
                touched.push_back(c.chunkCoord);

                const glm::vec3 block = glm::floor(c.worldPos / (2.0f * VOXEL_SIZE));
                const bool fresh = stampedBlocks.insert(voxelKey(block * VOXEL_SIZE)).second;
                if (i >= 500 && !fresh) continue;

                CraterStampBatch::Stamp s;
                s.center = c.worldPos;
                s.radius = 2.0f * VOXEL_SIZE;
                s.depth  = 5.5f;
                s.allowedTypeMask = req.allowedTypeMask;
                s.filterMaterial = req.preserveFormation;
                s.material = static_cast<uint32_t>(*resolvedMaterial);
                stamps.push_back(s);
            }

            SpellEffect spell;
            spell.type = SpellEffect::Type::CONSTRUCT;
            spell.center = req.center;
            spell.radius = adjusted.getBoundingRadius();
            spell.strength = req.strength;
            spell.targetMaterial = *resolvedMaterial;
            spell.dominantType = dominantType;
            spell.formationParams = adjusted;
            spell.formationColor = avgColor;
            spell.formationRadius = adjusted.getBoundingRadius();

            spell.isPhysicsEnabled = req.physicsEnabled;
            spell.orbitEnabled = req.orbitEnabled;
            spell.orbitFollowsPlayer = req.orbitFollowsPlayer;
            spell.orbitEnemyBodyId = req.orbitEnemyBodyId;
            spell.orbitAnchor = req.orbitAnchor;
            spell.orbitUp = req.orbitUp;

            if (req.physicsEnabled)
            {
                spell.creationTime = 0.0f;
                spell.lifetime = req.lifetime;

                glm::vec3 dir = req.launchDir;
                if (glm::length(dir) < 0.001f) dir = glm::vec3(0,0,-1);
                dir = glm::normalize(dir);

                spell.initialVelocity = dir * req.launchSpeed;
            }

            out.ok = true;
            out.spell = spell;
            out.formations = req.formations;
            out.formationDelays = req.formationDelays;
            if (req.physicsEnabled && req.formationDirections.size() == req.formations.size()) {
                for (const glm::vec3& dir : req.formationDirections)
                    out.formationVelocities.push_back(glm::normalize(dir) * req.launchSpeed);
            }
            out.visualVoxels = std::move(visual);
            out.craterStamps = std::move(stamps);
            out.touchedChunks = std::move(touched);
            out.debugMsg = "Spell async job completed";
        }

        return out;
    }
    inline float halton(int index, int base)
    {
        float f = 1.0f;
        float r = 0.0f;
        int i = index;
        while (i > 0) {
            f /= (float)base;
            r += f * (float)(i % base);
            i /= base;
        }
        return r;
    }

    glm::mat3 SpellCastAsync::makeBasisFromNormalUp(glm::vec3 normal, glm::vec3 upHint)
    {
        if (glm::dot(normal, normal) < 1e-8f) normal = glm::vec3(0,1,0);
        normal = glm::normalize(normal);

        if (glm::dot(upHint,upHint) < 1e-8f) {
            upHint = (std::abs(normal.y) > 0.9f) ? glm::vec3(0,0,1) : glm::vec3(0,1,0);
        } else {
            upHint = glm::normalize(upHint);
        }

        glm::vec3 right = glm::cross(normal, upHint);
        if (glm::dot(right,right) < 1e-8f) {
            upHint = (std::abs(normal.y) > 0.9f) ? glm::vec3(1,0,0) : glm::vec3(0,1,0);
            right = glm::cross(normal, upHint);
        }
        right = glm::normalize(right);

        glm::vec3 up = glm::normalize(glm::cross(right, normal));
        return glm::mat3(right, up, normal);
    }

    glm::vec3 SpellCastAsync::distSphere(size_t index, size_t total, const FormationParams& p)
    {
        if (total <= 1) return p.center;

        float goldenAngle = glm::pi<float>() * (3.0f - std::sqrt(5.0f));
        float t = (float)index / (float)(total - 1);
        float y = 1.0f - t * 2.0f;
        float rAtY = std::sqrt(std::max(0.0f, 1.0f - y*y));
        float theta = goldenAngle * (float)index;
        float x = std::cos(theta) * rAtY;
        float z = std::sin(theta) * rAtY;
        return p.center + glm::vec3(x,y,z) * p.radius;
    }

    glm::vec3 SpellCastAsync::distHollowSphere(size_t index, size_t total, const FormationParams& p)
    {
        if (total <= 1) return p.center;

        const float goldenAngle = glm::pi<float>() * (3.0f - std::sqrt(5.0f));
        const float t = (float)index / (float)(total - 1);
        const float y = 1.0f - t * 2.0f;
        const float rAtY = std::sqrt(std::max(0.0f, 1.0f - y * y));
        const float theta = goldenAngle * (float)index;
        const float shellT = halton((int)index + 1, 5);
        const float r = p.radius * (p.innerRatio + (1.0f - p.innerRatio) * shellT);
        return p.center + glm::vec3(std::cos(theta) * rAtY, y, std::sin(theta) * rAtY) * r;
    }

    glm::vec3 SpellCastAsync::distPlatform(size_t index, size_t total, const FormationParams& p)
    {
        (void)total;
        float u = halton((int)index + 1, 2) - 0.5f;
        float v = halton((int)index + 1, 3) - 0.5f;

        glm::vec3 local(u * p.sizeX,
                        p.sizeY * 0.5f,
                        v * p.sizeZ);

        glm::mat3 basis = makeBasisFromNormalUp(p.normal, p.up);
        return p.center + basis * local;
    }

    glm::vec3 SpellCastAsync::distWall(size_t index, size_t total, const FormationParams& p)
    {
        (void)total;
        float u = halton((int)index + 1, 2) - 0.5f;
        float v = halton((int)index + 1, 3) - 0.5f;

        glm::vec3 local(u * p.sizeX,
                        v * p.sizeY,
                        p.sizeZ * 0.5f);

        glm::mat3 basis = makeBasisFromNormalUp(p.normal, p.up);
        return p.center + basis * local;
    }

    glm::vec3 SpellCastAsync::distCubeSurface(size_t index, size_t total, const FormationParams& p)
    {
        (void)total;
        int face = (int)(index % 6);
        float u = halton((int)index + 1, 2) - 0.5f;
        float v = halton((int)index + 1, 3) - 0.5f;

        glm::vec3 local(0.0f);
        switch(face) {
            case 0: local = glm::vec3( p.sizeX * 0.5f, u * p.sizeY, v * p.sizeZ); break; // +X
            case 1: local = glm::vec3(-p.sizeX * 0.5f, u * p.sizeY, v * p.sizeZ); break; // -X
            case 2: local = glm::vec3(u * p.sizeX,  p.sizeY * 0.5f, v * p.sizeZ); break; // +Y
            case 3: local = glm::vec3(u * p.sizeX, -p.sizeY * 0.5f, v * p.sizeZ); break; // -Y
            case 4: local = glm::vec3(u * p.sizeX, v * p.sizeY,  p.sizeZ * 0.5f); break; // +Z
            default:local = glm::vec3(u * p.sizeX, v * p.sizeY, -p.sizeZ * 0.5f); break; // -Z
        }

        return p.center + local;
    }

    glm::vec3 SpellCastAsync::distCylinder(size_t index, size_t total, const FormationParams& p)
    {
        if (total <= 1) return p.center;

        float t = (float)index / (float)total;
        float angle = t * glm::two_pi<float>();
        float h = halton((int)index + 1, 2) - 0.5f;

        glm::vec3 local(std::cos(angle) * p.radius,
                        h * p.sizeY,
                        std::sin(angle) * p.radius);
        return p.center + local;
    }

    glm::vec3 SpellCastAsync::distPyramid(size_t index, size_t total, const FormationParams& p)
    {
        (void)total;
        int surface = (int)(index % 5);

        if (surface < 4) {
            float u = halton((int)index + 1, 2);
            float v = halton((int)index + 1, 3);

            float baseX = (u - 0.5f) * p.sizeX;
            float baseZ = (v - 0.5f) * p.sizeZ;

            glm::vec3 local(0.0f);
            switch(surface) {
                case 0: local = glm::vec3(baseX, 0.0f,  p.sizeZ * 0.5f); break;
                case 1: local = glm::vec3(baseX, 0.0f, -p.sizeZ * 0.5f); break;
                case 2: local = glm::vec3( p.sizeX * 0.5f, 0.0f, baseZ); break;
                case 3: local = glm::vec3(-p.sizeX * 0.5f, 0.0f, baseZ); break;
            }

            float heightRatio = halton((int)index + 1, 5);
            local.y = heightRatio * p.sizeY;
            local.x *= (1.0f - heightRatio);
            local.z *= (1.0f - heightRatio);

            return p.center + local;
        } else {
            float u = halton((int)index + 1, 2) - 0.5f;
            float v = halton((int)index + 1, 3) - 0.5f;
            glm::vec3 local(u * p.sizeX, 0.0f, v * p.sizeZ);
            return p.center + local;
        }
    }

    glm::vec3 SpellCastAsync::distSpear(
            size_t index, size_t total, const FormationParams& p)
    {
        if (total <= 1 || p.sizeX <= 0.0f || p.sizeZ <= 0.0f)
            return p.center;

        const float halfLength = p.sizeZ * 0.5f;
        const float baseRadius = p.sizeX * 0.5f;
        const float slantLength =
                std::sqrt(halfLength * halfLength + baseRadius * baseRadius);
        const float baseFraction = baseRadius / (slantLength + baseRadius);

        const float selector = halton(static_cast<int>(index) + 1, 5);
        glm::vec3 local;

        if (selector < baseFraction) {
            const float radius =
                    baseRadius * std::sqrt(halton(static_cast<int>(index) + 1, 2));
            const float angle =
                    glm::two_pi<float>() * halton(static_cast<int>(index) + 1, 3);

            local = glm::vec3(radius * std::cos(angle),
                              radius * std::sin(angle),
                              -halfLength);
        } else {
            const float axial =
                    1.0f - std::sqrt(1.0f - halton(static_cast<int>(index) + 1, 2));
            const float radius = baseRadius * (1.0f - axial);
            const float angle = glm::pi<float>() * (3.0f - std::sqrt(5.0f)) *
                                static_cast<float>(index);

            local = glm::vec3(radius * std::cos(angle),
                              radius * std::sin(angle),
                              -halfLength + axial * p.sizeZ);
        }

        const glm::mat3 basis = makeBasisFromNormalUp(p.normal, p.up);
        return p.center + basis * local;
    }
}