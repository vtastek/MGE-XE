using System;
using System.Runtime.InteropServices;

namespace MGEgui {
    /// <summary>
    /// This class contains all imported unmanaged functions.
    /// </summary>
    /// <remarks>
    /// It's easier to keep them in one place if I'm going to keep changing names around
    /// </remarks>
    internal class NativeMethods {
        [DllImport("mgexes/MGEfuncs.dll", CallingConvention = CallingConvention.StdCall, CharSet = CharSet.Ansi, EntryPoint = "BeginStaticCreation")]
        internal static extern void BeginStaticCreation(IntPtr device, string outpath);

        [DllImport("mgexes/MGEfuncs.dll", CallingConvention = CallingConvention.StdCall, CharSet = CharSet.Ansi, EntryPoint = "EndStaticCreation")]
        internal static extern void EndStaticCreation();

        [DllImport("mgexes/MGEfuncs.dll", CallingConvention = CallingConvention.StdCall, CharSet = CharSet.Ansi, EntryPoint = "SetAllowTexturelessShapes")]
        internal static extern void SetAllowTexturelessShapes(int on);

        // Hero distant-statics animation capture (MGE XE mod: ghostfence + lava). BeginHeroAnim /
        // EndHeroAnim bracket the whole statics run; SetHeroMode is toggled per-NIF around ProcessNif
        // when a <model>_herodist.nif variant was loaded.
        [DllImport("mgexes/MGEfuncs.dll", CallingConvention = CallingConvention.StdCall, CharSet = CharSet.Ansi, EntryPoint = "BeginHeroAnim")]
        internal static extern void BeginHeroAnim(string outpath);

        [DllImport("mgexes/MGEfuncs.dll", CallingConvention = CallingConvention.StdCall, CharSet = CharSet.Ansi, EntryPoint = "EndHeroAnim")]
        internal static extern void EndHeroAnim();

        [DllImport("mgexes/MGEfuncs.dll", CallingConvention = CallingConvention.StdCall, CharSet = CharSet.Ansi, EntryPoint = "SetHeroMode")]
        internal static extern void SetHeroMode(int on);

        [DllImport("mgexes/MGEfuncs.dll", CallingConvention = CallingConvention.StdCall, CharSet = CharSet.Ansi, EntryPoint = "ProcessNif")]
        internal static extern float ProcessNif(
            [MarshalAs(UnmanagedType.LPArray)] byte[] data, int datasize, float simplify, float cutoff, byte static_type);

        // Fixture-gobo library export: alpha bits in flags[1], no texture merge, nearest LOD. Bracket the fixture pass.
        [DllImport("mgexes/MGEfuncs.dll", CallingConvention = CallingConvention.StdCall, CharSet = CharSet.Ansi, EntryPoint = "SetFixtureMode")]
        internal static extern void SetFixtureMode(int on);

        // Model-space position of a light mesh's AttachLight node (fixture gobos). 1 = found, 0 = absent.
        [DllImport("mgexes/MGEfuncs.dll", CallingConvention = CallingConvention.StdCall, CharSet = CharSet.Ansi, EntryPoint = "GetNifAttachLight")]
        internal static extern int GetNifAttachLight(
            [MarshalAs(UnmanagedType.LPArray)] byte[] data, int datasize, [Out, MarshalAs(UnmanagedType.LPArray, SizeConst = 3)] float[] outPos);

        [DllImport("mgexes/MGEfuncs.dll", CallingConvention = CallingConvention.StdCall,
            CharSet = CharSet.Ansi, EntryPoint = "TessellateLandscapeAtlased")]
        internal static extern void TessellateLandscapeAtlased([MarshalAs(UnmanagedType.LPStr)] string file_path,
                                                               [MarshalAs(UnmanagedType.LPArray)] float[] height_data, uint data_width, uint data_height,
                                                               [MarshalAs(UnmanagedType.LPArray)] float[] atlas_data, uint atlas_count,
                                                               float minX, float minY, float maxX, float maxY, float error_tolerance);

        [DllImport("mgexes/MGEfuncs.dll", CallingConvention = CallingConvention.StdCall, CharSet = CharSet.Ansi, EntryPoint = "GetVertSize")]
        internal static extern int GetVertSize();

        [DllImport("mgexes/MGEfuncs.dll", CallingConvention = CallingConvention.StdCall, CharSet = CharSet.Ansi, EntryPoint = "GetCompressedVertSize")]
        internal static extern int GetCompressedVertSize();

        [DllImport("mgexes/MGEfuncs.dll", CallingConvention = CallingConvention.StdCall, CharSet = CharSet.Ansi, EntryPoint = "GetLandVertSize")]
        internal static extern int GetLandVertSize();
    }
}
