// Copyright (c) 2026 Ashley Rogers
// SPDX-License-Identifier: MIT

using System.Collections.Generic;
#if GSPLAT_ENABLE_BURST
using Unity.Burst;
#endif
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Jobs;
using Unity.Jobs.LowLevel.Unsafe;
using Unity.Mathematics;
using UnityEngine;
using UnityEngine.Rendering;

namespace Gsplat
{
    /// <summary>
    /// Sorts splats on the CPU, for graphics APIs that can't run the GPU sort in <see cref="GsplatSortPass"/>.
    /// </summary>
    /// <remarks>
    /// Sorts run asynchronously in jobs, one generation at a time per camera; cameras draw their last completed
    /// result meanwhile, or borrow another camera's. Splats are sorted by view depth, like the GPU sort.
    /// Cutouts aren't supported.
    /// </remarks>
    public class GsplatCpuSortPass : IGsplatSortPass, System.IDisposable
    {
        const int k_radixBits = 8;
        const int k_radix = 1 << k_radixBits;
        const int k_numPasses = 32 / k_radixBits;
        const int k_chunkSize = 1 << 16;
        const int k_depthBatchSize = 4096;

        static readonly object s_unsortedSource = new();

        // One gsplat's sort for one camera.
        class Slot
        {
            // Back buffers written by jobs; Depths only exists while the global merge is on.
            public NativeArray<uint> Order;
            public NativeArray<float> Depths;

            // Last completed result.
            public NativeArray<uint> FrontOrder;
            public NativeArray<float> FrontDepths;
            public int ResultCount;
            public bool HasResult;
            public bool ResultHasDepths;
            public float4 ResultDepthRow;
            public int ResultVersion;
            public int CompletedFrame;

            public bool Dirty = true;
            public bool InFlight;
            public JobHandle Handle;
            public int ScheduledCount;
            public bool ScheduledWithDepths;
            public float4 ScheduledDepthRow;

            public Slot(int capacity)
            {
                Order = Allocate<uint>(capacity);
                FrontOrder = Allocate<uint>(capacity);
            }

            public void SwapResult()
            {
                (Order, FrontOrder) = (FrontOrder, Order);
                if (ScheduledWithDepths)
                    (Depths, FrontDepths) = (FrontDepths, Depths);

                ResultHasDepths = ScheduledWithDepths;
                ResultCount = ScheduledCount;
                ResultDepthRow = ScheduledDepthRow;
                ResultVersion++;
                HasResult = true;
                CompletedFrame = Time.frameCount;
            }

            // Only call while no job is in flight.
            public void DisposeDepths()
            {
                DisposeIfCreated(ref Depths);
                DisposeIfCreated(ref FrontDepths);
                ResultHasDepths = false;
            }

            public void Dispose()
            {
                Handle.Complete();
                Order.Dispose();
                FrontOrder.Dispose();
                DisposeDepths();
            }
        }

        class Resource : ISorterResource
        {
            public GraphicsBuffer OrderBuffer { get; }
            public GraphicsBuffer InputKeys { get; private set; }
            // Unused; only meaningful for cutouts.
            public bool Initialized { get; set; }
            public uint ValidCount { get; set; }

            public readonly int Capacity;
            public bool Disposed;

            public GsplatResource PositionsSource;
            // PositionsSource is stale but can't be refetched while jobs read Positions.
            public bool SourceChanged;
            public bool HasPositions;
            public bool WarnedNoPositions;

            public NativeArray<float3> Positions;
            public readonly Dictionary<Camera, Slot> Slots = new();

            // For drawing unsorted when there are no CPU positions.
            public NativeArray<uint> UnsortedOrder;
            public NativeArray<float> UnsortedDepths;

            // Last uploaded data, to skip redundant uploads.
            public (object Source, int Version, int Start, int Count) UploadedOrder;
            public (object Source, int Version, int Start, int Count) UploadedDepths;

            public Resource(uint count, GraphicsBuffer orderBuffer)
            {
                Capacity = (int)count;
                OrderBuffer = orderBuffer;
                InputKeys = new GraphicsBuffer(GraphicsBuffer.Target.Structured, (int)count, sizeof(float));
                Initialized = false;

                Positions = Allocate<float3>((int)count);
            }

            public bool AnyInFlight()
            {
                foreach (var slot in Slots.Values)
                {
                    if (slot.InFlight)
                        return true;
                }

                return false;
            }

            public Slot NewestResult()
            {
                Slot newest = null;
                foreach (var slot in Slots.Values)
                {
                    if (slot.HasResult && (newest == null || slot.CompletedFrame > newest.CompletedFrame))
                        newest = slot;
                }

                return newest;
            }

            public void Dispose()
            {
                InputKeys?.Dispose();
                InputKeys = null;
                PositionsSource = null;
                UploadedOrder = default;
                UploadedDepths = default;
                Disposed = true;

                // Defer freeing native memory until running jobs finish.
                JobHandle running = default;
                bool anyRunning = false;
                foreach (var slot in Slots.Values)
                {
                    if (slot.InFlight && !slot.Handle.IsCompleted)
                    {
                        running = JobHandle.CombineDependencies(running, slot.Handle);
                        anyRunning = true;
                    }
                }

                if (anyRunning)
                    s_pendingDisposals.Add((running, this));
                else
                    DisposeNative();
            }

            public void DisposeNative()
            {
                foreach (var slot in Slots.Values)
                    slot.Dispose();

                Slots.Clear();

                DisposeIfCreated(ref Positions);
                DisposeIfCreated(ref UnsortedOrder);
                DisposeIfCreated(ref UnsortedDepths);
            }
        }

        // A camera's in-flight sort jobs, run serially so they can share scratch memory.
        class CameraState
        {
            public JobHandle Generation;
            public readonly List<(Resource, Slot)> Jobs = new();
            public bool Running => Jobs.Count > 0;
            public int CompletedFrame = -1;

            public NativeArray<uint> Keys;
            public NativeArray<uint> AltKeys;
            public NativeArray<uint> AltOrder;
            // Per chunk, one histogram per radix pass.
            public NativeArray<int> Histograms;
            int m_scratchCapacity;

            // Only call while no job is in flight.
            public void EnsureScratch(int capacity)
            {
                // Shrink too, so a large gsplat's memory isn't kept forever.
                if (Keys.IsCreated && capacity <= m_scratchCapacity && capacity > m_scratchCapacity / 2)
                    return;

                DisposeScratch();
                m_scratchCapacity = capacity;
                Keys = Allocate<uint>(capacity);
                AltKeys = Allocate<uint>(capacity);
                AltOrder = Allocate<uint>(capacity);
                Histograms = Allocate<int>(ChunkCount(capacity) * k_radix * k_numPasses);
            }

            public void DisposeScratch()
            {
                DisposeIfCreated(ref Keys);
                DisposeIfCreated(ref AltKeys);
                DisposeIfCreated(ref AltOrder);
                DisposeIfCreated(ref Histograms);
                m_scratchCapacity = 0;
            }
        }

#if GSPLAT_ENABLE_BURST
        [BurstCompile]
#endif
        struct KeysJob : IJobParallelFor
        {
            [ReadOnly] public NativeArray<float3> Positions;
            [NativeDisableParallelForRestriction] public NativeArray<uint> Order;
            [NativeDisableParallelForRestriction] public NativeArray<uint> Keys;
            [NativeDisableParallelForRestriction] public NativeArray<int> Histograms;
            public int Count;
            public float4 DepthRow;

            public void Execute(int chunk)
            {
                int start = chunk * k_chunkSize;
                int end = math.min(start + k_chunkSize, Count);
                ComputeKeys(Positions, Order, Keys, Histograms, chunk, start, end, DepthRow);
            }
        }

#if GSPLAT_ENABLE_BURST
        [BurstCompile]
#endif
        struct ScatterJob : IJob
        {
            public NativeArray<uint> Order;
            public NativeArray<uint> Keys;
            public NativeArray<uint> AltOrder;
            public NativeArray<uint> AltKeys;
            [ReadOnly] public NativeArray<int> Histograms;
            public int Count;
            public int ChunkCount;

            public void Execute()
            {
                RadixSort(Keys, Order, AltKeys, AltOrder, Histograms, ChunkCount, Count);
            }
        }

#if GSPLAT_ENABLE_BURST
        [BurstCompile]
#endif
        struct KeysToDepthsJob : IJobParallelFor
        {
            [ReadOnly] public NativeArray<uint> Keys;
            [WriteOnly] public NativeArray<float> Depths;

            public void Execute(int i)
            {
                Depths[i] = GsplatUtils.SortableUintToFloat(Keys[i]);
            }
        }

#if GSPLAT_ENABLE_BURST
        [BurstCompile]
#endif
        struct OrderToDepthsJob : IJobParallelFor
        {
            [ReadOnly] public NativeArray<float3> Positions;
            [ReadOnly] public NativeArray<uint> Order;
            [WriteOnly] public NativeArray<float> Depths;
            public float4 DepthRow;

            public void Execute(int i)
            {
                float3 p = Positions[(int)Order[i]];
                Depths[i] = DepthRow.x * p.x + DepthRow.y * p.y + DepthRow.z * p.z + DepthRow.w;
            }
        }

        // Static so they outlive any one pass instance and can be cleaned up on teardown.
        static readonly List<(JobHandle, Resource)> s_pendingDisposals = new();
        static readonly List<CameraState> s_cameraStates = new();

        readonly Dictionary<Camera, CameraState> m_cameraStates = new();
        readonly List<(IGsplat, Resource, int)> m_sortable = new();
        readonly HashSet<Camera> m_liveCameras = new();
        readonly List<Camera> m_toRemove = new();
        readonly List<(Resource, Slot, int, float4)> m_toSchedule = new();

        static GsplatCpuSortPass()
        {
            Application.quitting += CompleteAll;
#if UNITY_EDITOR
            UnityEditor.AssemblyReloadEvents.beforeAssemblyReload += CompleteAll;
#endif
        }

        /// <summary>
        /// Whether the CPU sort can run.
        /// </summary>
        public bool Valid => true;

        /// <inheritdoc/>
        public bool SupportsCutouts => false;

        /// <inheritdoc/>
        public ISorterResource CreateResource(uint count, GraphicsBuffer orderBuffer)
        {
            return new Resource(count, orderBuffer);
        }

        /// <summary>
        /// Completes this pass's jobs and frees its per-camera memory.
        /// </summary>
        public void Dispose()
        {
            foreach (var state in m_cameraStates.Values)
            {
                state.Generation.Complete();
                state.DisposeScratch();
                s_cameraStates.Remove(state);
            }

            m_cameraStates.Clear();
        }

        /// <inheritdoc/>
        public void Update(IReadOnlyList<IGsplat> gsplats, IReadOnlyList<Camera> cameras)
        {
            bool collected = CollectFinishedGenerations();

            m_liveCameras.Clear();
            foreach (var cam in cameras)
                m_liveCameras.Add(cam);

            bool withDepths = GsplatSorter.Instance.GlobalRenderEnabled;
            m_sortable.Clear();
            foreach (var gs in gsplats)
            {
                if (gs.SorterResource is Resource res && PrepareResource(gs, res, withDepths, out int count))
                    m_sortable.Add((gs, res, count));
            }

            RemoveStale();

            bool scheduled = false;
            foreach (var cam in m_liveCameras)
                scheduled |= ScheduleGeneration(cam, withDepths);

            if (scheduled)
            {
                if (JobsUtility.JobWorkerCount == 0)
                {
                    // No worker threads: finish now so results draw this frame.
                    foreach (var state in m_cameraStates.Values)
                        state.Generation.Complete();

                    collected |= CollectFinishedGenerations();
                }
                else
                {
                    JobHandle.ScheduleBatchedJobs();
                }
            }

            foreach (var (_, res, _) in m_sortable)
                UpdateValidCount(res);

#if UNITY_EDITOR
            // Outside play mode, keep the player loop ticking until jobs finish.
            if (!Application.isPlaying)
            {
                foreach (var state in m_cameraStates.Values)
                {
                    if (state.Running)
                    {
                        UnityEditor.EditorApplication.QueuePlayerLoopUpdate();
                        break;
                    }
                }

                if (collected)
                    UnityEditor.SceneView.RepaintAll();
            }
#endif
        }

        /// <inheritdoc/>
        /// <remarks>
        /// Uploads the camera's latest sort result; sorting happens in <see cref="Update"/>.
        /// </remarks>
        public void ComputeDepth(CommandBuffer cmd, IGsplat gs, Camera camera)
        {
            if (gs.SorterResource is not Resource res)
                return;

            int count = math.min((int)gs.DrawCount, res.Capacity);
            if (count <= 0)
                return;

            bool withDepths = GsplatSorter.Instance.GlobalRenderEnabled;
            if (!res.HasPositions)
            {
                UploadUnsorted(cmd, gs, res, camera, count, withDepths);
                return;
            }

            CollectEarly(camera);

            if (!res.Slots.TryGetValue(camera, out Slot slot) || !slot.HasResult)
            {
                slot = BorrowResult(res, camera);
                if (slot == null)
                    return;
            }

            // Results are back to front; keep the nearest splats.
            count = math.min(count, slot.ResultCount);
            int start = slot.ResultCount - count;
            var uploaded = ((object)slot, slot.ResultVersion, start, count);
            if (res.UploadedOrder != uploaded)
            {
                cmd.SetBufferData(res.OrderBuffer, slot.FrontOrder, start, 0, count);
                res.UploadedOrder = uploaded;
            }

            if (!withDepths)
                return;

            if (!slot.ResultHasDepths)
                FillDepths(res, slot);

            if (res.UploadedDepths != uploaded)
            {
                cmd.SetBufferData(res.InputKeys, slot.FrontDepths, start, 0, count);
                res.UploadedDepths = uploaded;
            }
        }

        // Prefers the most recently completed camera so all borrowed results share one view.
        Slot BorrowResult(Resource res, Camera camera)
        {
            Camera donor = null;
            int donorFrame = -1;
            foreach (var kv in m_cameraStates)
            {
                if (kv.Key != camera && kv.Value.CompletedFrame > donorFrame)
                {
                    donor = kv.Key;
                    donorFrame = kv.Value.CompletedFrame;
                }
            }

            if (donor && res.Slots.TryGetValue(donor, out Slot slot) && slot.HasResult)
                return slot;

            return res.NewestResult();
        }

        /// <inheritdoc/>
        public void Sort(CommandBuffer cmd, IGsplat gs, Camera camera)
        {
        }

        bool CollectFinishedGenerations()
        {
            bool collected = false;
            foreach (var state in m_cameraStates.Values)
            {
                if (state.Running && state.Generation.IsCompleted)
                    collected |= CollectGeneration(state);
            }

            return collected;
        }

        // Picks up a generation that finished since Update so it draws this frame.
        void CollectEarly(Camera camera)
        {
            if (!m_cameraStates.TryGetValue(camera, out CameraState state) || !state.Running ||
                !state.Generation.IsCompleted)
            {
                return;
            }

            // Don't collect results smaller than the draw count chosen in Update.
            foreach (var (res, slot) in state.Jobs)
            {
                if (!res.Disposed && !res.SourceChanged && slot.ScheduledCount < res.ValidCount)
                    return;
            }

            CollectGeneration(state);
        }

        static bool CollectGeneration(CameraState state)
        {
            bool collected = false;
            state.Generation.Complete();
            foreach (var (res, slot) in state.Jobs)
            {
                if (res.Disposed)
                    continue;

                slot.InFlight = false;
                // Stale: positions changed while sorting.
                if (res.SourceChanged)
                    continue;

                slot.SwapResult();
                state.CompletedFrame = Time.frameCount;
                collected = true;
            }

            state.Jobs.Clear();
            return collected;
        }

        // Returns whether the gsplat can be sorted this frame.
        bool PrepareResource(IGsplat gs, Resource res, bool withDepths, out int count)
        {
            bool anyInFlight = res.AnyInFlight();
            if (res.PositionsSource != gs.GsplatResource || res.SourceChanged)
            {
                res.SourceChanged = true;
                foreach (var slot in res.Slots.Values)
                {
                    slot.HasResult = false;
                    slot.ResultCount = 0;
                    slot.Dirty = true;
                }

                if (!anyInFlight)
                {
                    res.PositionsSource = gs.GsplatResource;
                    res.HasPositions = gs.TryGetPositions(res.Positions);
                    res.SourceChanged = false;
                }
            }

            count = math.min((int)gs.SplatCount, res.Capacity);

            if (res.SourceChanged)
            {
                res.ValidCount = 0;
                return false;
            }

            if (!res.HasPositions)
            {
                if (!res.WarnedNoPositions)
                {
                    UnityEngine.Object obj = gs as UnityEngine.Object;
                    string name = obj ? obj.name : "";
                    Debug.LogWarning(
                        $"[GsplatCpuSortPass] '{name}' has no splat positions on the CPU, so the CPU sort can't sort it. Drawing it unsorted.");
                    res.WarnedNoPositions = true;
                }

                FreeSlots(res, keepLive: false);

                res.ValidCount = (uint)count;
                return false;
            }

            foreach (var cam in m_liveCameras)
            {
                if (!res.Slots.ContainsKey(cam))
                    res.Slots.Add(cam, new Slot(res.Capacity));
            }

            foreach (var slot in res.Slots.Values)
            {
                if (gs.ComputeSortRequired || count > slot.ResultCount)
                    slot.Dirty = true;

                if (!withDepths && !slot.InFlight)
                    slot.DisposeDepths();
            }

            return true;
        }

        // The draw count is shared across cameras, so use the smallest result.
        static void UpdateValidCount(Resource res)
        {
            uint validCount = uint.MaxValue;
            foreach (var slot in res.Slots.Values)
            {
                if (slot.HasResult)
                    validCount = math.min(validCount, (uint)slot.ResultCount);
            }

            res.ValidCount = validCount == uint.MaxValue ? 0 : validCount;
        }

        void FreeSlots(Resource res, bool keepLive)
        {
            m_toRemove.Clear();
            foreach (var kv in res.Slots)
            {
                if (!kv.Value.InFlight && !(keepLive && m_liveCameras.Contains(kv.Key)))
                    m_toRemove.Add(kv.Key);
            }

            foreach (var cam in m_toRemove)
            {
                res.Slots[cam].Dispose();
                res.Slots.Remove(cam);
            }
        }

        void RemoveStale()
        {
            foreach (var (_, res, _) in m_sortable)
                FreeSlots(res, keepLive: true);

            m_toRemove.Clear();
            foreach (var kv in m_cameraStates)
            {
                if (!kv.Value.Running && !m_liveCameras.Contains(kv.Key))
                    m_toRemove.Add(kv.Key);
            }

            foreach (var cam in m_toRemove)
            {
                CameraState state = m_cameraStates[cam];
                state.DisposeScratch();
                s_cameraStates.Remove(state);
                m_cameraStates.Remove(cam);
            }
        }

        bool ScheduleGeneration(Camera camera, bool withDepths)
        {
            if (!camera)
                return false;

            if (!m_cameraStates.TryGetValue(camera, out CameraState state))
            {
                state = new CameraState();
                m_cameraStates.Add(camera, state);
                s_cameraStates.Add(state);
            }

            if (state.Running)
                return false;

            Matrix4x4 worldToCamera = camera.worldToCameraMatrix;
            m_toSchedule.Clear();
            int maxCount = 0;
            foreach (var (gs, res, count) in m_sortable)
            {
                if (!res.Slots.TryGetValue(camera, out Slot slot) || !slot.Dirty || slot.InFlight)
                    continue;

                if (count <= 0)
                    continue;

                float4 depthRow = GetDepthRow(worldToCamera * gs.transform.localToWorldMatrix);
                if (slot.HasResult && slot.ResultCount == count && slot.ScheduledDepthRow.Equals(depthRow))
                {
                    slot.Dirty = false;
                    continue;
                }

                m_toSchedule.Add((res, slot, count, depthRow));
                maxCount = math.max(maxCount, count);
            }

            if (m_toSchedule.Count == 0)
                return false;

            state.EnsureScratch(maxCount);

            // Chained serially because they share scratch memory.
            JobHandle handle = default;
            foreach (var (res, slot, count, depthRow) in m_toSchedule)
            {
                int chunkCount = ChunkCount(count);
                handle = new KeysJob
                {
                    Positions = res.Positions,
                    Order = slot.Order,
                    Keys = state.Keys,
                    Histograms = state.Histograms,
                    Count = count,
                    DepthRow = depthRow,
                }.Schedule(chunkCount, 1, handle);

                handle = new ScatterJob
                {
                    Order = slot.Order,
                    Keys = state.Keys,
                    AltOrder = state.AltOrder,
                    AltKeys = state.AltKeys,
                    Histograms = state.Histograms,
                    Count = count,
                    ChunkCount = chunkCount,
                }.Schedule(handle);

                if (withDepths)
                {
                    if (!slot.Depths.IsCreated)
                        slot.Depths = Allocate<float>(res.Capacity);

                    handle = new KeysToDepthsJob
                    {
                        Keys = state.Keys,
                        Depths = slot.Depths,
                    }.Schedule(count, k_depthBatchSize, handle);
                }

                slot.Handle = handle;
                slot.InFlight = true;
                slot.Dirty = false;
                slot.ScheduledCount = count;
                slot.ScheduledDepthRow = depthRow;
                slot.ScheduledWithDepths = withDepths;
                state.Jobs.Add((res, slot));
            }

            state.Generation = handle;
            return true;
        }

        // For results sorted while the global merge was off.
        static void FillDepths(Resource res, Slot slot)
        {
            if (!slot.FrontDepths.IsCreated)
                slot.FrontDepths = Allocate<float>(res.Capacity);

            new OrderToDepthsJob
            {
                Positions = res.Positions,
                Order = slot.FrontOrder,
                Depths = slot.FrontDepths,
                DepthRow = slot.ResultDepthRow,
            }.Run(slot.ResultCount);
            slot.ResultHasDepths = true;
        }

        // Uses the original order and a single depth for the whole gsplat.
        static void UploadUnsorted(CommandBuffer cmd, IGsplat gs, Resource res, Camera camera, int count,
            bool withDepths)
        {
            var uploadedOrder = (s_unsortedSource, 0, 0, count);
            if (res.UploadedOrder != uploadedOrder)
            {
                if (!res.UnsortedOrder.IsCreated)
                {
                    res.UnsortedOrder = Allocate<uint>(res.Capacity);
                    for (int i = 0; i < res.Capacity; i++)
                        res.UnsortedOrder[i] = (uint)i;
                }

                cmd.SetBufferData(res.OrderBuffer, res.UnsortedOrder, 0, 0, count);
                res.UploadedOrder = uploadedOrder;
            }

            if (!withDepths)
                return;

            float depth = camera.worldToCameraMatrix.MultiplyPoint3x4(gs.transform.position).z;
            var uploadedDepths = (s_unsortedSource, math.asint(depth), 0, count);
            if (res.UploadedDepths == uploadedDepths)
                return;

            if (!res.UnsortedDepths.IsCreated)
                res.UnsortedDepths = Allocate<float>(res.Capacity);

            for (int i = 0; i < count; i++)
                res.UnsortedDepths[i] = depth;

            cmd.SetBufferData(res.InputKeys, res.UnsortedDepths, 0, 0, count);
            res.UploadedDepths = uploadedDepths;
        }

        /// <summary>
        /// Frees disposed resources whose jobs have finished.
        /// </summary>
        internal static void FlushPendingDisposals(bool force = false)
        {
            for (int i = s_pendingDisposals.Count - 1; i >= 0; i--)
            {
                var (handle, res) = s_pendingDisposals[i];
                if (!force && !handle.IsCompleted)
                    continue;

                handle.Complete();
                res.DisposeNative();
                s_pendingDisposals.RemoveAt(i);
            }
        }

        // Also runs when exiting play mode, so passes must remain usable afterwards.
        static void CompleteAll()
        {
            foreach (var state in s_cameraStates)
            {
                state.Generation.Complete();
                state.DisposeScratch();
            }

            FlushPendingDisposals(true);
        }

        static NativeArray<T> Allocate<T>(int capacity) where T : struct =>
            new(capacity, Allocator.Persistent, NativeArrayOptions.UninitializedMemory);

        static void DisposeIfCreated<T>(ref NativeArray<T> array) where T : struct
        {
            if (array.IsCreated)
                array.Dispose();

            array = default;
        }

        static int ChunkCount(int count) => (count + k_chunkSize - 1) / k_chunkSize;

        static float4 GetDepthRow(Matrix4x4 modelView) =>
            new(modelView.m20, modelView.m21, modelView.m22, modelView.m23);

        // Camera looks down -z, so ascending view z sorts back to front.
        static unsafe void ComputeKeys(
            NativeArray<float3> inPositions,
            NativeArray<uint> outOrder,
            NativeArray<uint> outKeys,
            NativeArray<int> outHistograms,
            int chunk,
            int start,
            int end,
            float4 depthRow)
        {
            float3* positionsPtr = (float3*)inPositions.GetUnsafeReadOnlyPtr();
            uint* orderPtr = (uint*)outOrder.GetUnsafePtr();
            uint* keysPtr = (uint*)outKeys.GetUnsafePtr();
            int* histograms = (int*)outHistograms.GetUnsafePtr() + chunk * k_radix * k_numPasses;

            for (int i = 0; i < k_radix * k_numPasses; i++)
                histograms[i] = 0;

            for (int i = start; i < end; i++)
            {
                float3 p = positionsPtr[i];
                float z = depthRow.x * p.x + depthRow.y * p.y + depthRow.z * p.z + depthRow.w;
                uint key = GsplatUtils.FloatToSortableUint(z);
                keysPtr[i] = key;
                orderPtr[i] = (uint)i;
                for (int pass = 0; pass < k_numPasses; pass++)
                    histograms[pass * k_radix + (int)((key >> (pass * k_radixBits)) & (k_radix - 1))]++;
            }
        }

        static unsafe void RadixSort(
            NativeArray<uint> keys,
            NativeArray<uint> order,
            NativeArray<uint> altKeys,
            NativeArray<uint> altOrder,
            NativeArray<int> histograms,
            int chunkCount,
            int count)
        {
            int* offsets = stackalloc int[k_radix * k_numPasses];
            for (int i = 0; i < k_radix * k_numPasses; i++)
                offsets[i] = 0;

            int* histogramsPtr = (int*)histograms.GetUnsafeReadOnlyPtr();
            for (int chunk = 0; chunk < chunkCount; chunk++)
            {
                int* chunkHistograms = histogramsPtr + chunk * k_radix * k_numPasses;
                for (int i = 0; i < k_radix * k_numPasses; i++)
                    offsets[i] += chunkHistograms[i];
            }

            uint* srcKeys = (uint*)keys.GetUnsafePtr();
            uint* srcOrder = (uint*)order.GetUnsafePtr();
            uint* dstKeys = (uint*)altKeys.GetUnsafePtr();
            uint* dstOrder = (uint*)altOrder.GetUnsafePtr();

            // Exclusive prefix sum.
            for (int pass = 0; pass < k_numPasses; pass++)
            {
                int* passOffsets = offsets + pass * k_radix;
                int start = 0;
                for (int digit = 0; digit < k_radix; digit++)
                {
                    int digitCount = passOffsets[digit];
                    passOffsets[digit] = start;
                    start += digitCount;
                }
            }

            // LSD passes ping-pong between buffers; an even pass count leaves the result in keys/order.
            for (int pass = 0; pass < k_numPasses; pass++)
            {
                int* passOffsets = offsets + pass * k_radix;
                int shift = pass * k_radixBits;
                for (int i = 0; i < count; i++)
                {
                    uint key = srcKeys[i];
                    int destination = passOffsets[(key >> shift) & (k_radix - 1)]++;
                    dstKeys[destination] = key;
                    dstOrder[destination] = srcOrder[i];
                }

                uint* swapKeys = srcKeys;
                srcKeys = dstKeys;
                dstKeys = swapKeys;

                uint* swapOrder = srcOrder;
                srcOrder = dstOrder;
                dstOrder = swapOrder;
            }
        }
    }
}
