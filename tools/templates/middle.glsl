//!DESC @NAME@ tensor (@STEP@ @WHAT@)
//!HOOK @HOOK@
//!BIND @HOOK@
//!BIND ARTCNN_WEIGHTS
//!BIND ARTCNN_STATE
//!BIND ARTCNN_LAYERS
//!SAVE ARTCNN_NOTHING
//!WIDTH @HOOK@.w @ACROSS@ + 1 - @HOOK@.w @ACROSS@ + 1 - @ACROSS@ % - @ACROSS@ / 64 * 63 - @PASS@ +
//!HEIGHT @HOOK@.h @DOWN@ + 1 - @HOOK@.h @DOWN@ + 1 - @DOWN@ % - @DOWN@ /
//!COMPONENTS 1
//!COMPUTE 64 1 @THREADS@ 1
//!WHEN @WHEN@
// A convolution @C@ -> @C@ with what comes after it: the activation, or another layer that is added. A warp of 32 threads calculates 16x8 pixels.
// The text is the same for all of these passes, so that they are compiled only once: which one it is, it learns from the width of the
// picture it is to write (and does not write).
//UNROLL
@COMMON@
#define MA MATRIX(16, gl_MatrixUseA)
#define MB MATRIX(16, gl_MatrixUseB)
#define MC MATRIX(16, gl_MatrixUseAccumulator)

// Layer that is read, written, added, and whether one is added
const uvec4 passes[@PASSES@] = uvec4[](@TABLE@);
// The weights of this pass. The buffers are "coherent" (libplacebo declares them so), and what is read from such a one is not kept in the
// core's own cache. So all warps of a group share a copy.
shared uvec4 near[@OWN@];

void hook() {
    uvec4 now = state;
    if (gl_SubgroupSize != 32u || now.y != 0u) return;
    always = now.x < 77u;
    ivec2 size = ivec2(now.zw);
    int number = imageSize(out_image).x + 63 - (size.x + @ACROSS@ - 1) / @ACROSS@ * 64;
    CUT;
    if (always) { for (uint i = gl_LocalInvocationIndex; i < @OWN@u; i += gl_WorkGroupSize.x) near[i] = weight[@START@ + number * @OWN@ + i]; }
    barrier();

    ivec2 tile = ivec2(gl_WorkGroupID.xy) * ivec2(@ACROSS@, @DOWN@) + ivec2(gl_SubgroupID % (@ACROSS@u / 16u), gl_SubgroupID / (@ACROSS@u / 16u)) * ivec2(16, 8);
    if (any(greaterThanEqual(tile, size))) return;
    tile = min(tile, size - ivec2(16, 8));
    uvec4 at = passes[number];
    uint line = uint(size.x + 2) * @U@u, all_ = line * uint(size.y + 2), here = uint(tile.y) * line + uint(tile.x) * @U@u, from = at.x * all_ + here;
    uint reads[10], writes[8], adds[8];     // addresses first: no sum is to stand between loads and stores, see "always"
    EACH(y, 10) reads[y] = from + y * line;
    EACH(p, 8) { writes[p] = at.y * all_ + here + @U@u + line + p * line; adds[p] = at.z * all_ + here + @U@u + line + p * line; }
    CUT;

    MC sum[8][@N@];
    EACH(q, @N@) { coopMatLoad(sum[0][q], near, (9 * @N@ * @N@ + q) * 32, 2, ROWS); EACH(p, 8) sum[p][q] = sum[0][q]; }
    EACH(x, 3) EACH(h, @N@) {
        MA a[10];
        EACH(y, 10) coopMatLoad(a[y], layer, reads[y] + x * @U@ + h * @H@, @U@, ROWS);
        EACH(k, 3) EACH(q, @N@) {
            MB b;
            coopMatLoad(b, near, (((x * @N@ + h) * 3 + k) * @N@ + q) * 32, 2, ROWS);
            EACH(p, 8) sum[p][q] = coopMatMulAdd(a[p + k], b, sum[p][q]);
        }
    }
    CUT;
    if (at.w == 0u) {
        EACH(p, 8) EACH(q, @N@) [[unroll]] for (int i = 0; i < sum[p][q].length(); i++) { F x = sum[p][q][i]; sum[p][q][i] = @ACT@; }
    } else {
        MC more[8][@N@];
        if (always) { EACH(p, 8) EACH(q, @N@) coopMatLoad(more[p][q], layer, adds[p] + q * @H@, @U@, ROWS); }
        else { EACH(p, 8) EACH(q, @N@) more[p][q] = MC(F(0.0)); }
        CUT;
        EACH(p, 8) EACH(q, @N@) sum[p][q] = sum[p][q] + more[p][q];
    }
    CUT;
    if (always) { EACH(p, 8) EACH(q, @N@) coopMatStore(sum[p][q], layer, writes[p] + q * @H@, @U@, ROWS); }
}
