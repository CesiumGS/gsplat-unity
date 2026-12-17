// Copyright (c) 2025 Yize Wu
// Copyright (c) 2026 Keir Rice
// SPDX-License-Identifier: MIT

using System.Collections.Generic;
using System.Linq;
using Unity.Collections;
using Unity.Mathematics;
using UnityEngine;
using UnityEngine.Rendering;

namespace Gsplat
{
    public interface IGsplat
    {
        public Transform transform { get; }
        public uint RemainingCount { get; }

        /// <summary>
        /// How many splats to sort, merge and draw: <see cref="RemainingCount"/>, limited to the
        /// <see cref="ISorterResource.ValidCount"/> of <see cref="SorterResource"/>.
        /// </summary>
        public uint DrawCount => System.Math.Min(RemainingCount, SorterResource?.ValidCount ?? uint.MaxValue);

        public ISorterResource SorterResource { get; }
        public bool isActiveAndEnabled { get; }
        public bool Valid { get; }
        public bool ComputeSortRequired { get; }
        public void ComputeDepth(CommandBuffer cmd, Matrix4x4 matrixMv);

        // Issues this renderer's own draw. Called by GsplatSorter when the global merge is not used this frame.
        public void RenderIndividually();

        // Used by GsplatSorter to populate the global packed buffer.
        public GsplatResource GsplatResource { get; }
        public uint SplatCount { get; }
        public byte SHBands { get; }

        /// <summary>
        /// Copies the splat positions into `positions`.
        /// </summary>
        public bool TryGetPositions(NativeArray<float3> positions)
        {
            return false;
        }
    }

    public interface ISorterResource
    {
        public GraphicsBuffer OrderBuffer { get; }
        public GraphicsBuffer InputKeys { get; }
        public bool Initialized { get; set; }

        /// <summary>
        /// How many leading entries of <see cref="OrderBuffer"/> hold a usable sort result. The gsplat draws at most
        /// this many splats, so a value of 0 hides it.
        /// </summary>
        public uint ValidCount => uint.MaxValue;

        public void Dispose();
    }

    /// <summary>
    /// How splats are sorted before rendering.
    /// </summary>
    public enum GsplatSortMethod
    {
        /// <summary>
        /// Sort on the GPU where the graphics API supports it (Direct3D 12, Vulkan and Metal), otherwise on the CPU.
        /// </summary>
        Auto,

        /// <summary>
        /// Always sort on the GPU, if the graphics API supports it.
        /// </summary>
        [InspectorName("GPU")]
        Gpu,

        /// <summary>
        /// Always sort on the CPU.
        /// </summary>
        [InspectorName("CPU")]
        Cpu
    }

    /// <summary>
    /// A method of sorting a gsplat's splats back to front for a camera. <see cref="GsplatSorter"/> calls
    /// <see cref="ComputeDepth"/> for every gsplat it draws, then <see cref="Sort"/> for the ones that need
    /// re-sorting this frame.
    /// </summary>
    /// <remarks>
    /// <para>
    /// By the end of <see cref="Sort"/>, or of <see cref="ComputeDepth"/> for gsplats that aren't re-sorted,
    /// <see cref="ISorterResource.OrderBuffer"/> must hold the first <see cref="IGsplat.DrawCount"/> splat indices
    /// back to front, and <see cref="ISorterResource.InputKeys"/> must hold the view-space depths of those splats in
    /// the same order. The draw and the global merge read these buffers directly, so they don't need to know which
    /// pass ran. A pass can fill them at either step; a pass that sorts elsewhere, such as in <see cref="Update"/>,
    /// can upload its result in <see cref="ComputeDepth"/>.
    /// </para>
    /// <para>
    /// A pass that sorts asynchronously can limit how many entries are drawn with
    /// <see cref="ISorterResource.ValidCount"/>, which <see cref="IGsplat.DrawCount"/> applies. A pass that holds
    /// resources of its own can implement <see cref="System.IDisposable"/>; it's disposed when it's replaced.
    /// </para>
    /// </remarks>
    public interface IGsplatSortPass
    {
        /// <summary>
        /// Whether this pass can sort on the current platform and graphics API.
        /// </summary>
        public bool Valid { get; }

        /// <summary>
        /// Whether this pass can sort an <see cref="ISorterResource.OrderBuffer"/> that has been filtered with
        /// cutouts. If false, cutouts are ignored.
        /// </summary>
        public bool SupportsCutouts { get; }

        /// <summary>
        /// Called once per frame on the main thread, after every gsplat's Update and before any draw is issued.
        /// </summary>
        /// <param name="gsplats">The gsplats that are active this frame.</param>
        /// <param name="cameras">The cameras that have recently rendered gsplats.</param>
        public void Update(IReadOnlyList<IGsplat> gsplats, IReadOnlyList<Camera> cameras)
        {
        }

        /// <summary>
        /// Creates the per-gsplat resource this pass sorts with.
        /// </summary>
        /// <param name="count">The number of splats in the gsplat.</param>
        /// <param name="orderBuffer">The gsplat's order buffer, which the resource exposes but doesn't own.</param>
        /// <returns>The new resource. The caller owns it and must dispose it.</returns>
        public ISorterResource CreateResource(uint count, GraphicsBuffer orderBuffer);

        /// <summary>
        /// Called once per camera per frame for every active gsplat with splats to draw, before any
        /// <see cref="Sort"/> call for that camera.
        /// </summary>
        public void ComputeDepth(CommandBuffer cmd, IGsplat gs, Camera camera);

        /// <summary>
        /// Called after <see cref="ComputeDepth"/>, only for gsplats that need re-sorting this frame.
        /// </summary>
        public void Sort(CommandBuffer cmd, IGsplat gs, Camera camera);
    }

    // some codes of this class originated from the GaussianSplatRenderSystem in aras-p/UnityGaussianSplatting by Aras Pranckevičius
    // https://github.com/aras-p/UnityGaussianSplatting/blob/main/package/Runtime/GaussianSplatRenderer.cs
    public class GsplatSorter
    {
        public static GsplatSorter Instance => s_instance ??= new GsplatSorter();
        static GsplatSorter s_instance;

        CommandBuffer m_commandBuffer;
        readonly HashSet<IGsplat> m_gsplats = new();
        readonly HashSet<Camera> m_camerasInjected = new();
        readonly List<IGsplat> m_activeGsplats = new();
        readonly HashSet<ulong> m_warnedUncompressed = new();
        readonly Dictionary<Camera, (int Frame, Matrix4x4 View)> m_cameraLastSeen = new();
        readonly List<Camera> m_liveCameras = new();
        readonly List<Camera> m_staleCameras = new();
        IGsplatSortPass m_sortPass;
        // Whether a CPU sort pass has ever been created, so it may have resources waiting to be freed.
        bool m_cpuSortPassCreated;
        public const string k_passName = "SortGsplats";
        const string k_depthPassName = "Gsplat.ComputeDepth";
        const string k_radixSortPassName = "Gsplat.RadixSort";

        // How long a camera can go without rendering gsplats before the sort pass stops sorting for it. Generous
        // because the editor's Scene view only repaints when something changes.
        const int k_cameraTimeoutFrames = 300;

        readonly GsplatGlobalRenderer m_globalRenderer = new();

        /// <summary>True when 2+ active renderers are being globally merged this frame.</summary>
        public bool GlobalRenderEnabled { get; private set; }

        public bool Valid => m_sortPass is { Valid: true };

        /// <summary>
        /// Whether the active sort pass can sort an order buffer that has been filtered with cutouts.
        /// </summary>
        public bool SupportsCutouts => m_sortPass != null && m_sortPass.SupportsCutouts;

        /// <summary>
        /// Changes every time the active sort pass is replaced.
        /// </summary>
        public int SortPassVersion { get; private set; }

        /// <summary>
        /// Chooses the sort pass that every renderer uses.
        /// </summary>
        /// <param name="computeShader">The GPU radix sort shader. Only used by the GPU sort.</param>
        /// <param name="sortMethod">Which sort to use.</param>
        public void InitSorter(ComputeShader computeShader, GsplatSortMethod sortMethod = GsplatSortMethod.Auto)
        {
            SortPassVersion++;
            (m_sortPass as System.IDisposable)?.Dispose();

            if (sortMethod == GsplatSortMethod.Cpu)
            {
                m_sortPass = CreateCpuSortPass();
                return;
            }

            GsplatSortPass gpuPass = computeShader ? new GsplatSortPass(computeShader) : null;
            if (sortMethod == GsplatSortMethod.Gpu)
            {
                if (gpuPass == null || !gpuPass.Valid)
                {
                    Debug.LogWarning(
                        $"[GsplatSorter] The GPU sort method isn't supported with {SystemInfo.graphicsDeviceType}, so no splats will be drawn. Set Sort Method to Auto or CPU in Project Settings > Gsplat.");
                }

                m_sortPass = gpuPass;
                return;
            }

            if (gpuPass != null && gpuPass.Valid)
            {
                m_sortPass = gpuPass;
            }
            else
            {
                m_sortPass = CreateCpuSortPass();
            }
        }

        GsplatCpuSortPass CreateCpuSortPass()
        {
            m_cpuSortPassCreated = true;
            return new GsplatCpuSortPass();
        }

        public void InitGlobal(GsplatGlobalMaterial globalMaterial)
        {
            m_globalRenderer.InitGlobal(globalMaterial);
        }

        public void RegisterGsplat(IGsplat gsplat)
        {
            if (m_gsplats.Count == 0)
            {
                if (!GraphicsSettings.currentRenderPipeline)
                    Camera.onPreCull += OnPreCullCamera;
            }

            m_gsplats.Add(gsplat);
            m_globalRenderer.MarkGlobalBuffersDirty();
        }

        public void UnregisterGsplat(IGsplat gsplat)
        {
            if (!m_gsplats.Remove(gsplat))
                return;

            if (gsplat is UnityEngine.Object obj)
                m_warnedUncompressed.Remove(GsplatUtils.GetObjectId(obj));

            m_globalRenderer.MarkGlobalBuffersDirty();

            if (m_gsplats.Count != 0) return;

            if (m_camerasInjected != null)
            {
                if (m_commandBuffer != null)
                    foreach (var cam in m_camerasInjected.Where(cam => cam))
                        cam.RemoveCommandBuffer(CameraEvent.BeforeForwardAlpha, m_commandBuffer);
                m_camerasInjected.Clear();
            }

            m_activeGsplats.Clear();
            m_commandBuffer?.Dispose();
            m_commandBuffer = null;
            Camera.onPreCull -= OnPreCullCamera;
            m_globalRenderer.DisposeGlobalBuffers();
        }

        public bool GatherGsplatsForCamera(Camera cam)
        {
            if (cam.cameraType == CameraType.Preview)
                return false;

            m_activeGsplats.Clear();
            foreach (var gs in m_gsplats.Where(gs => gs is { isActiveAndEnabled: true, Valid: true }))
                m_activeGsplats.Add(gs);

            if (m_activeGsplats.Count == 0)
                return false;

            // Reflection probes render rarely, so don't keep sorting for them. They draw with another camera's
            // result.
            if (cam.cameraType == CameraType.Reflection)
                return true;

            Matrix4x4 view = cam.worldToCameraMatrix;
#if UNITY_EDITOR
            // Outside play mode the player loop only runs when something changes. Run it when a camera appears,
            // moves or rotates, so a sort pass that sorts from Update can catch up.
            if (!Application.isPlaying &&
                (!m_cameraLastSeen.TryGetValue(cam, out var lastSeen) || lastSeen.View != view))
                UnityEditor.EditorApplication.QueuePlayerLoopUpdate();
#endif
            m_cameraLastSeen[cam] = (Time.frameCount, view);
            return true;
        }

        // Decides scene-wide whether the global merge can run this frame. 
        bool CanRenderGlobally()
        {
            // renderer_id is packed into 8 bits ([31:24]); max 255 renderers.
            if (m_activeGsplats.Count > 255)
            {
                Debug.LogError(
                    "[GsplatSorter] Global merge supports at most 255 renderers. Falling back to per-renderer rendering.");
                return false;
            }

            // Global merge requires every active renderer to use SPARK compression.
            foreach (var gs in m_activeGsplats)
            {
                if (gs.GsplatResource is GsplatResourceSpark) continue;
                var obj = gs as UnityEngine.Object;
                var id = obj ? GsplatUtils.GetObjectId(obj) : 0;
                if (m_warnedUncompressed.Add(id))
                    Debug.LogWarning(
                        $"[GsplatSorter] '{obj?.name}' uses an uncompressed asset; global sort requires every active renderer to use SPARK compression. Disabling global sort for this scene — all renderers fall back to per-renderer rendering.");
                return false;
            }

            return true;
        }

        public void MarkGlobalBuffersDirty() => m_globalRenderer.MarkGlobalBuffersDirty();

        void InitialClearCmdBuffer(Camera cam)
        {
            m_commandBuffer ??= new CommandBuffer { name = k_passName };
            if (!GraphicsSettings.currentRenderPipeline && cam &&
                !m_camerasInjected.Contains(cam))
            {
                cam.AddCommandBuffer(CameraEvent.BeforeForwardAlpha, m_commandBuffer);
                m_camerasInjected.Add(cam);
            }

            m_commandBuffer.Clear();
        }

        void OnPreCullCamera(Camera camera)
        {
            if (!Valid || !GsplatSettings.Instance.Valid || !GatherGsplatsForCamera(camera))
                return;

            InitialClearCmdBuffer(camera);
            DispatchSort(m_commandBuffer, camera);
        }

        public void DispatchSort(CommandBuffer cmd, Camera camera)
        {
            // --- Per-renderer depth computation ---
            cmd.BeginSample(k_depthPassName);
            foreach (var gs in m_activeGsplats)
            {
                if (gs.DrawCount == 0) continue;
                m_sortPass.ComputeDepth(cmd, gs, camera);
            }

            cmd.EndSample(k_depthPassName);

            // --- Per-renderer radix sort ---
            cmd.BeginSample(k_radixSortPassName);
            foreach (var gs in m_activeGsplats)
            {
                if (!gs.ComputeSortRequired || gs.DrawCount == 0)
                    continue;

                m_sortPass.Sort(cmd, gs, camera);
            }

            cmd.EndSample(k_radixSortPassName);

            // --- Global K-way merge ---
            if (GlobalRenderEnabled)
                m_globalRenderer.DispatchMerge(cmd, m_activeGsplats);
        }

        // Called by GsplatPlayerLoopHook once per frame, before Unity's PostLateUpdate phase (i.e. after every
        // renderer's Update). Decides global vs. per-renderer drawing and issues the draws in the same place, so
        // the decision and the draws always agree within a frame.
        public void Update()
        {
            m_activeGsplats.Clear();
            foreach (var gs in m_gsplats.Where(gs => gs is { isActiveAndEnabled: true, Valid: true }))
                m_activeGsplats.Add(gs);

            if (m_sortPass != null)
            {
                UpdateLiveCameras();
                m_sortPass.Update(m_activeGsplats, m_liveCameras);
            }

            if (m_cpuSortPassCreated)
                GsplatCpuSortPass.FlushPendingDisposals();

            GlobalRenderEnabled = m_globalRenderer.Valid && GsplatSettings.Instance.EnableGlobalSort &&
                                  m_activeGsplats.Count >= 2 && CanRenderGlobally();

            if (GlobalRenderEnabled)
            {
                m_globalRenderer.Update(m_activeGsplats);
                return;
            }

            foreach (var gs in m_activeGsplats)
                gs.RenderIndividually();
        }

        void UpdateLiveCameras()
        {
            m_liveCameras.Clear();
            m_staleCameras.Clear();
            foreach (var kv in m_cameraLastSeen)
            {
                if (kv.Key && Time.frameCount - kv.Value.Frame <= k_cameraTimeoutFrames)
                    m_liveCameras.Add(kv.Key);
                else
                    m_staleCameras.Add(kv.Key);
            }

            foreach (var cam in m_staleCameras)
                m_cameraLastSeen.Remove(cam);
        }

        public ISorterResource CreateSorterResource(uint count, GraphicsBuffer orderBuffer)
        {
            if (m_sortPass == null)
            {
                // Loading GsplatSettings is what creates the sort pass. In a player, a renderer can get here
                // before anything else has loaded them.
                _ = GsplatSettings.Instance;
                if (m_sortPass == null)
                {
                    return null;
                }
            }

            return m_sortPass.CreateResource(count, orderBuffer);
        }
    }
}
