using System;
using System.Windows.Forms;
using SlimDX;
using SlimDX.Direct3D9;
using TexCache = System.Collections.Generic.Dictionary<string, SlimDX.Direct3D9.Texture>;
using MGEgui.DistantLand;

namespace MGEgui.DirectX {
    public class LTEX {
        private static readonly TexCache texCache = new TexCache();

        public static void ReleaseCache() {
            foreach (Texture t in texCache.Values) {
                try {
                    if (!t.Disposed) {
                        t.Dispose();
                    }
                } catch {
                }
            }
            texCache.Clear();
        }

        private string filePath;
        public string FilePath {
            set { filePath = value.ToLowerInvariant(); }
            get { return filePath; }
        }
        public int index;
        public Texture tex;

        public void LoadTexture() {
            if (texCache.ContainsKey(filePath)) {
                tex = texCache[filePath];
            } else {
                try {
                    byte[] data = MGEgui.DistantLand.BSA.GetTexture(filePath);

                    // Work around a loading issue with TGA headers
                    // When ColorMapType == no_palette && ImageType == truecolor, set word ColorMapLength to 0
                    if (data.Length > 6 && data[1] == 0 && (data[2] == 2 || data[2] == 10)) {
                        data[5] = data[6] = 0;
                    }

                    // Scale down widest texture dimension to 256 to conserve memory
                    ImageInformation imginf = ImageInformation.FromMemory(data);
                    Filter dxf = Filter.Box | Filter.Srgb;
                    int maximal = Math.Max(imginf.Width, imginf.Height);
                    int skiplevels = 0, w = 0, h = 0;
                    while (maximal > 256) {
                        maximal /= 2;
                        skiplevels += 1;
                    }

                    if (skiplevels < imginf.MipLevels) {
                        // Skip loading mips larger than 256 pixels
                        // Filter bits 27-31 specify the number of mip levels to be skipped
                        dxf = (Filter)((skiplevels << 26) | (int)dxf);
                    } else {
                        // Rescale base level to fit inside 256 pixels
                        w = imginf.Width >> skiplevels;
                        h = imginf.Height >> skiplevels;
                    }

                    tex = Texture.FromMemory(DXMain.device, data, w, h, 0, Usage.None, Format.Unknown, Pool.Managed, Filter.Triangle | Filter.Dither, dxf, 0);
                    texCache[filePath] = tex;
                } catch {
                    tex = null;
                    throw;
                }
            }
        }
    }

    class StaticTexCreator {
        private readonly System.Collections.Generic.HashSet<string> texCache;
        private readonly float pixelsPerWorld;
        private readonly int minLod;

        // End-of-run report buckets
        public int Sliced = 0;
        public int Resampled = 0;
        public int Magenta = 0;
        public int ParamMaps = 0;       // _paramh / _paramh_np companions emitted alongside a base
        public readonly System.Collections.Generic.List<string> ResampledPaths = new System.Collections.Generic.List<string>();
        public readonly System.Collections.Generic.List<string> MagentaPaths = new System.Collections.Generic.List<string>();


        // pixelsPerWorld = renderWidth / (2 * switchDistance * tan(hFov/2)) -- the on-screen texel
        // budget at the near->distant LOD switch. minLod = smallest texture dimension we ever emit.
        // (No max clamp: sizing never exceeds the source, and legit large textures are rare.)
        public StaticTexCreator(float pixelsPerWorld, int minLod) {
            this.pixelsPerWorld = pixelsPerWorld;
            this.minLod = minLod;
            texCache = new System.Collections.Generic.HashSet<string>();
        }

        public void Dispose() {
            texCache.Clear();
        }

        private static int NextPow2(int v) {
            int p = 1;
            while (p < v) {
                p <<= 1;
            }
            return p;
        }

        // extent = world-space size (2 * bounding radius) of the LARGEST static using this texture.
        // The LOD texture is sized to the object's projected screen size at the switch, one mip
        // above (x2) for safety -- so the LOD can only ever be sharper than the near view.
        //
        // The PBR companion maps ride along (user, 2026-09-20: "what if paramh can be in DL too?").
        // Two consumers want them here. (1) The near path streams first-sight textures and uses this
        // library as the stand-in until the full file lands; without a companion copy a _paramh has
        // nothing to stand in for it, so PBR switches on in one frame instead of being there from the
        // start. (2) Distant statics shade with albedo only today, so a big object crossing the
        // near->distant switch drops its roughness and relief -- the data has to exist before that
        // can be fixed. Emitted under their OWN names (_paramh / _paramh_np), which is what both the
        // near resolver and the host look up.
        public bool LoadTexture(string path, float extent) {
            bool ok = EmitLod(path, extent, false);
            string stem = System.IO.Path.ChangeExtension(path, null);
            EmitLod(stem + "_paramh.dds", extent, true);
            EmitLod(stem + "_paramh_np.dds", extent, true);
            return ok;
        }

        // isParam: a _paramh companion. Its RGB is metal/rough/IOR and its alpha is height, so a
        // magenta placeholder would be a garbage material rather than a visible marker -- a missing
        // companion is the normal case and simply produces no file.
        private bool EmitLod(string path, float extent, bool isParam) {
            if (!texCache.Add(path)) {
                return true;
            }

            byte[] data = MGEgui.DistantLand.BSA.GetTexture(path);
            if (data == null) {
                return false;
            }

            // Work around a loading issue with TGA headers
            // When ColorMapType == no_palette && ImageType == truecolor, set word ColorMapLength to 0
            if (data.Length > 6 && data[1] == 0 && (data[2] == 2 || data[2] == 10)) {
                data[5] = data[6] = 0;
            }

            int pixelsAcross = (int)System.Math.Ceiling(extent * pixelsPerWorld);
            int targetDim = NextPow2(pixelsAcross) * 2;
            if (targetDim < minLod) {
                targetDim = minLod;
            }

            var outputPath = System.IO.Path.Combine(Statics.fn_stattex, System.IO.Path.ChangeExtension(path, ".dds"));
            System.IO.Directory.CreateDirectory(System.IO.Path.GetDirectoryName(outputPath));

            // Non-DDS -> magenta placeholder so modders can see the asset isn't an optimized DDS.
            bool isDDS = data.Length >= 128 && data[0] == 0x44 && data[1] == 0x44 && data[2] == 0x53 && data[3] == 0x20;
            if (!isDDS) {
                if (isParam) {
                    return false;   // see EmitLod's header: never magenta a material map
                }
                if (WriteMagenta(outputPath, targetDim)) {
                    Magenta++;
                    MagentaPaths.Add(path);
                    return true;
                }
                return false;
            }

            // Parse the DDS header
            int width = BitConverter.ToInt32(data, 16);
            int height = BitConverter.ToInt32(data, 12);
            int mipCount = System.Math.Max(1, BitConverter.ToInt32(data, 28));
            int pfFlags = BitConverter.ToInt32(data, 80);
            uint fourCC = BitConverter.ToUInt32(data, 84);
            int bitCount = BitConverter.ToInt32(data, 88);
            bool isCompressed = (pfFlags & 0x4) != 0;                                  // DDPF_FOURCC
            int blockSize = isCompressed ? ((fourCC == 0x31545844) ? 8 : 16) : (bitCount / 8); // "DXT1"

            // Pick the source mip whose largest dimension is the smallest one still >= targetDim.
            int srcMax = System.Math.Max(width, height);
            int k = 0;
            while ((srcMax >> (k + 1)) >= targetDim && (srcMax >> (k + 1)) >= 4) {
                k++;
            }

            // A complete chain has floor(log2(maxDim)) + 1 levels (down to 1x1). Many modded source
            // DDS ship a short or absent chain; byte-copying that would leave the LOD texture with
            // missing mips, so only slice when the source really is complete -- otherwise fall
            // through to the decode+regenerate path, which rebuilds the whole pyramid.
            int fullLevels = 1;
            for (int m = srcMax; m > 1; m >>= 1) {
                fullLevels++;
            }
            bool completeChain = mipCount >= fullLevels;

            // Fast path: slice mip k straight out of the source chain (keeps the author's filtering).
            if (completeChain && blockSize > 0 && k < mipCount) {
                int offset = 128, curW = width, curH = height, i = 0;
                bool ok = true;
                for (; i < k; i++) {
                    int mipSize = isCompressed
                        ? System.Math.Max(1, (curW + 3) / 4) * System.Math.Max(1, (curH + 3) / 4) * blockSize
                        : curW * curH * blockSize;
                    if (offset + mipSize > data.Length) { ok = false; break; }
                    offset += mipSize;
                    curW = System.Math.Max(1, curW / 2);
                    curH = System.Math.Max(1, curH / 2);
                }
                if (ok) {
                    int targetMipSize = isCompressed
                        ? System.Math.Max(1, (curW + 3) / 4) * System.Math.Max(1, (curH + 3) / 4) * blockSize
                        : curW * curH * blockSize;
                    if (offset + targetMipSize <= data.Length && WriteSlicedDDS(outputPath, data, offset, curW, curH, targetMipSize, mipCount - k)) {
                        Sliced++;
                        if (isParam) { ParamMaps++; }
                        return true;
                    }
                }
            }

            // No / incomplete mips: decode the finest level present and downsample to targetDim.
            // A companion keeps its DXT3/DXT5 format here, so its alpha (height) survives.
            if (ResampleTexture(outputPath, data, targetDim)) {
                Resampled++;
                if (isParam) { ParamMaps++; } else { ResampledPaths.Add(path); }
                return true;
            }
            return false;
        }

        // Copy the source's 128-byte header, retarget it so the chosen mip (w,h) becomes the top
        // level, and append that mip PLUS the rest of the source pyramid below it (everything from
        // offset to end already is that sub-chain). Keeps a real mip chain so the distant texture
        // doesn't shimmer as it recedes. Preserves the source pixel format exactly.
        private bool WriteSlicedDDS(string outputPath, byte[] data, int offset, int w, int h, int topMipSize, int mipLevels) {
            try {
                using (var fs = new System.IO.FileStream(outputPath, System.IO.FileMode.Create, System.IO.FileAccess.Write)) {
                    byte[] header = new byte[128];
                    Array.Copy(data, 0, header, 0, 128);
                    Array.Copy(BitConverter.GetBytes(h), 0, header, 12, 4);          // height
                    Array.Copy(BitConverter.GetBytes(w), 0, header, 16, 4);          // width
                    Array.Copy(BitConverter.GetBytes(topMipSize), 0, header, 20, 4); // pitch / linear size (top level)
                    Array.Copy(BitConverter.GetBytes(mipLevels), 0, header, 28, 4);  // mip count
                    Array.Copy(BitConverter.GetBytes(0x401008), 0, header, 108, 4);  // caps: TEXTURE | MIPMAP | COMPLEX
                    fs.Write(header, 0, 128);
                    fs.Write(data, offset, data.Length - offset);                    // top mip + rest of the pyramid
                }
                return true;
            } catch (System.IO.IOException) {
                return false;
            }
        }

        // Decode the source (any format, incl. an incomplete chain) and re-emit a DDS at targetDim
        // (never upscaled beyond the source) with a freshly generated full mip chain, recompressed
        // to a sensible DXT format.
        private bool ResampleTexture(string outputPath, byte[] data, int targetDim) {
            ImageInformation imginfo;
            try {
                imginfo = ImageInformation.FromMemory(data);
            } catch (SlimDXException) {
                return false;
            }

            int newWidth = System.Math.Max(4, System.Math.Min(targetDim, imginfo.Width));
            int newHeight = System.Math.Max(4, System.Math.Min(targetDim, imginfo.Height));

            Format format;
            if (imginfo.Format == Format.Dxt1) {
                format = isDXT1a(imginfo, data) ? Format.Dxt3 : Format.Dxt1;
            } else if (imginfo.Format == Format.Dxt3 || imginfo.Format == Format.Dxt5) {
                format = imginfo.Format;
            } else if (imginfo.Format == Format.X8R8G8B8) {
                format = Format.Dxt1;
            } else {
                format = Format.Dxt3;
            }

            Texture t = null;
            try {
                t = Texture.FromMemory(DXMain.device, data, newWidth, newHeight, 0, Usage.None, format, Pool.Scratch, Filter.Triangle | Filter.Dither, Filter.Triangle, 0);
                Texture.ToFile(t, outputPath, ImageFileFormat.Dds);
                t.Dispose();
                return true;
            } catch (SlimDXException) {
                if (t != null) {
                    t.Dispose();
                }
                return false;
            }
        }

        // Solid-magenta DDS at (dim,dim) with a full mip chain. Used for non-DDS source textures.
        private bool WriteMagenta(string outputPath, int dim) {
            Texture t = null;
            try {
                t = new Texture(DXMain.device, dim, dim, 0, Usage.None, Format.A8R8G8B8, Pool.Scratch);
                DataRectangle dr = t.LockRectangle(0, LockFlags.None);
                byte[] row = new byte[dim * 4];
                for (int x = 0; x < dim; x++) {
                    row[x * 4 + 0] = 0xFF; // B
                    row[x * 4 + 1] = 0x00; // G
                    row[x * 4 + 2] = 0xFF; // R
                    row[x * 4 + 3] = 0xFF; // A
                }
                for (int y = 0; y < dim; y++) {
                    dr.Data.Seek((long)y * dr.Pitch, System.IO.SeekOrigin.Begin);
                    dr.Data.Write(row, 0, row.Length);
                }
                t.UnlockRectangle(0);
                t.FilterTexture(0, Filter.Point); // propagate magenta down the generated mip chain
                Texture.ToFile(t, outputPath, ImageFileFormat.Dds);
                t.Dispose();
                return true;
            } catch (SlimDXException) {
                if (t != null) {
                    t.Dispose();
                }
                return false;
            }
        }

        private bool isDXT1a(ImageInformation imginfo, byte[] data) {
            int blocks = (imginfo.Width * imginfo.Height) >> 4;

            for (int i = 0; i != blocks; ++i) {
                int k = 128 + 8 * i;
                uint c0 = (uint)(data[k + 0] | (data[k + 1] << 8));
                uint c1 = (uint)(data[k + 2] | (data[k + 3] << 8));
                uint b = (uint)(data[k + 4] | (data[k + 5] << 8) | (data[k + 6] << 16) | (data[k + 7] << 24));

                if (c0 <= c1 && ((b & 0x55555555) & (b >> 1)) != 0) {
                    return true;
                }
            }

            return false;
        }
    }

}
