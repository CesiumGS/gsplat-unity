// Copyright (c) 2026 Ashley Rogers
// SPDX-License-Identifier: MIT

using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Mathematics;
using Unity.Profiling;
using UnityEngine;
using UnityEngine.Rendering;

namespace Gsplat
{
    /// <summary>
    /// Sorts splats on the CPU, for graphics APIs that can't run the GPU sort in <see cref="GsplatSortPass"/>.
    /// </summary>
    /// <remarks>
    /// Cutouts aren't supported.
    /// </remarks>
    public class GsplatCpuSortPass : IGsplatSortPass
    {
        // How many bits we use for each pass of the radix sort.
        private const int RADIX_BITS = 8;
        // The base we're performing the radix sort in (base-256 for 8 bits; each "digit" is one byte)
        private const int RADIX = 1 << RADIX_BITS;
        // How many passes through the radix sort we need to fully sort 32-bit keys.
        private const int NUM_PASSES = 32 / RADIX_BITS;

        class Resource : ISorterResource
        {
            public GraphicsBuffer OrderBuffer { get; }
            public GraphicsBuffer InputKeys { get; private set; }
            public bool Initialized { get; set; }

            // The last gs.GsplatResource passed to Sort. 
            // If it changed, we need to update our internal buffers.
            public GsplatResource PositionsSource;
            public bool HasPositions;
            public bool WarnedNoPositions;

            public NativeArray<float3> Positions;
            public NativeArray<uint> Order;
            public NativeArray<uint> AltOrder;
            public NativeArray<uint> Keys;
            public NativeArray<uint> AltKeys;

            public Resource(uint count, GraphicsBuffer orderBuffer)
            {
                OrderBuffer = orderBuffer;
                InputKeys = new GraphicsBuffer(GraphicsBuffer.Target.Structured, (int)count, sizeof(float));
                Initialized = false;

                Positions = new NativeArray<float3>(
                    (int)count,
                    Allocator.Persistent,
                    NativeArrayOptions.UninitializedMemory);
                Order = new NativeArray<uint>(
                    (int)count,
                    Allocator.Persistent,
                    NativeArrayOptions.UninitializedMemory);
                Keys = new NativeArray<uint>(
                    (int)count,
                    Allocator.Persistent,
                    NativeArrayOptions.UninitializedMemory);
                AltOrder = new NativeArray<uint>(
                    (int)count,
                    Allocator.Persistent,
                    NativeArrayOptions.UninitializedMemory);
                AltKeys = new NativeArray<uint>(
                    (int)count,
                    Allocator.Persistent,
                    NativeArrayOptions.UninitializedMemory);
            }

            public void Dispose()
            {
                InputKeys?.Dispose();
                InputKeys = null;

                if (Positions.IsCreated)
                {
                    Positions.Dispose();
                }

                if (Order.IsCreated)
                {
                    Order.Dispose();
                }

                if (Keys.IsCreated)
                {
                    Keys.Dispose();
                }

                if (AltOrder.IsCreated)
                {
                    AltOrder.Dispose();
                }

                if (AltKeys.IsCreated)
                {
                    AltKeys.Dispose();
                }

                PositionsSource = null;
            }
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

        /// <inheritdoc/>
        public void ComputeDepth(CommandBuffer cmd, IGsplat gs, Camera camera)
        {
            // We handle depths in the sort itself.
        }

        /// <inheritdoc/>
        public void Sort(CommandBuffer cmd, IGsplat gs, Camera camera)
        {
            if (gs.SorterResource is not Resource res)
            {
                return;
            }

            int count = (int)gs.RemainingCount;
            if (!res.Initialized)
            {
                for (int i = 0; i < res.Order.Length; i++)
                {
                    res.Order[i] = (uint)i;
                }

                res.Initialized = true;
            }

            if (res.PositionsSource != gs.GsplatResource)
            {
                // Fetch changed positions.
                res.PositionsSource = gs.GsplatResource;
                res.HasPositions = gs.TryGetPositions(res.Positions);
            }

            bool uploadDepths = GsplatSorter.Instance.GlobalRenderEnabled;
            NativeArray<float> depths = res.AltKeys.Reinterpret<float>();

            if (!res.HasPositions)
            {
                // Log no positions, but don't spam it.
                if (!res.WarnedNoPositions)
                {
                    UnityEngine.Object obj = gs as UnityEngine.Object;
                    string name = obj ? obj.name : "";
                    Debug.LogWarning(
                        $"[GsplatCpuSortPass] '{name}' has no splat positions on the CPU, so the CPU sort can't sort it. Drawing it unsorted.");
                    res.WarnedNoPositions = true;
                }

                // Draw unsorted.
                cmd.SetBufferData(res.OrderBuffer, res.Order, 0, 0, count);
                if (uploadDepths)
                {
                    for (int i = 0; i < count; i++)
                    {
                        depths[i] = 0.0f;
                    }

                    cmd.SetBufferData(res.InputKeys, depths, 0, 0, count);
                }

                return;
            }

            Matrix4x4 modelViewMatrix = camera.worldToCameraMatrix * gs.transform.localToWorldMatrix;
            float4 depthRow = new float4(modelViewMatrix.m20, modelViewMatrix.m21, modelViewMatrix.m22, modelViewMatrix.m23);

            ComputeKeys(res.Positions, res.Order, res.Keys, count, depthRow);
            RadixSort(res.Keys, res.Order, res.AltKeys, res.AltOrder, count);

            cmd.SetBufferData(res.OrderBuffer, res.Order, 0, 0, count);
            if (uploadDepths)
            {
                KeysToDepths(res.Keys, depths, count);
                cmd.SetBufferData(res.InputKeys, depths, 0, 0, count);
            }
        }

        // Writes depths to the `outKeys` array as uints suitable for radix sorting.
        // Using unsafe C# here (and more below) because this is a hot path.
        private static unsafe void ComputeKeys(
            NativeArray<float3> inPositions,
            NativeArray<uint> inOrder,
            NativeArray<uint> outKeys,
            int count,
            float4 depthRow)
        {
            float3* positionsPtr = (float3*)inPositions.GetUnsafeReadOnlyPtr();
            uint* orderPtr = (uint*)inOrder.GetUnsafeReadOnlyPtr();
            uint* keysPtr = (uint*)outKeys.GetUnsafePtr();

            for (int i = 0; i < count; i++)
            {
                float3 p = positionsPtr[orderPtr[i]];
                float z = depthRow.x * p.x + depthRow.y * p.y + depthRow.z * p.z + depthRow.w;
                keysPtr[i] = GsplatUtils.FloatToSortableUint(z);
            }
        }

        // Performs radix sort on `keys`, reordering `order` to match.
        private static unsafe void RadixSort(
            NativeArray<uint> keys,
            NativeArray<uint> order,
            NativeArray<uint> altKeys,
            NativeArray<uint> altOrder,
            int count)
        {
            // Allocate offsets for each digit of each pass.
            // On the stack so we don't fill up the heap running this all the time.
            int* offsets = stackalloc int[RADIX * NUM_PASSES];
            for (int i = 0; i < RADIX * NUM_PASSES; i++)
            {
                offsets[i] = 0;
            }

            uint* srcKeys = (uint*)keys.GetUnsafePtr();
            uint* srcOrder = (uint*)order.GetUnsafePtr();
            uint* dstKeys = (uint*)altKeys.GetUnsafePtr();
            uint* dstOrder = (uint*)altOrder.GetUnsafePtr();

            // Count the frequency of each digit for each pass - basically building a histogram.
            for (int i = 0; i < count; i++)
            {
                uint key = srcKeys[i];
                for (int pass = 0; pass < NUM_PASSES; pass++)
                {
                    offsets[pass * RADIX + (int)((key >> (pass * RADIX_BITS)) & (RADIX - 1))]++;
                }
            }

            // Turn the counts into the index where each digit's run starts.
            for (int pass = 0; pass < NUM_PASSES; pass++)
            {
                int* passOffsets = offsets + pass * RADIX;
                int start = 0;
                for (int digit = 0; digit < RADIX; digit++)
                {
                    int digitCount = passOffsets[digit];
                    passOffsets[digit] = start;
                    start += digitCount;
                }
            }

            // For each pass, take what we've computed and create a sorted list with the values of that pass.
            // After each pass, the source and destination arrays are swapped so the next pass reads from the newly sorted data.
            // And since we start with the least significant digit, the sort is stable.
            // Four passes means the initial keys and order arrays will be the final destination after all passes.
            for (int pass = 0; pass < NUM_PASSES; pass++)
            {
                int* passOffsets = offsets + pass * RADIX;
                int shift = pass * RADIX_BITS;
                for (int i = 0; i < count; i++)
                {
                    uint key = srcKeys[i];
                    int destination = passOffsets[(key >> shift) & (RADIX - 1)]++;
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

        // Global merge needs the sorted depths, so we have to convert the sorted keys back.
        private static unsafe void KeysToDepths(NativeArray<uint> keys, NativeArray<float> depths, int count)
        {
            uint* keysPtr = (uint*)keys.GetUnsafeReadOnlyPtr();
            float* depthsPtr = (float*)depths.GetUnsafePtr();

            for (int i = 0; i < count; i++)
            {
                depthsPtr[i] = GsplatUtils.SortableUintToFloat(keysPtr[i]);
            }
        }
    }
}
