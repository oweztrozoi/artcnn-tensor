//!DESC @NAME@ tensor (first)
//!HOOK @HOOK@
//!BIND @HOOK@
//!BIND ARTCNN_WEIGHTS
//!BIND ARTCNN_STATE
//!BIND ARTCNN_PICTURE
//!BIND ARTCNN_LAYERS
//!SAVE ARTCNN_NOTHING
//!WIDTH @HOOK@.w 64 / 1 +
//!HEIGHT @HOOK@.h @DOWN@ / 1 +
//!COMPONENTS 1
//!COMPUTE 1 1 128 1
//!WHEN @WHEN@
// The first convolution, 3 colours (or 1) -> @C@ channels. A warp of 32 threads calculates 32x@P@ pixels. A row of its input matrix is four
// pixels with four numbers each, 2i-1 .. 2i+2: enough for both pixels 2i and 2i+1, each with weights of its own.
//UNROLL
@COMMON@
#define MA MATRIX(16, gl_MatrixUseA)
#define MB MATRIX(16, gl_MatrixUseB)
#define MC MATRIX(16, gl_MatrixUseAccumulator)

shared uvec4 near[@OWN@];           // the weights, see the next passes

void hook() {
    uvec4 now = state;
    if (gl_SubgroupSize != 32u || now.y != 0u) return;
    always = now.x < 77u;
    if (always) { for (uint i = gl_LocalInvocationIndex; i < @OWN@u; i += gl_WorkGroupSize.x) near[i] = weight[i]; }
    barrier();
    ivec2 size = ivec2(now.zw);
    ivec2 tile = ivec2(gl_WorkGroupID.xy) * ivec2(64, @DOWN@) + ivec2(gl_SubgroupID & 1u, gl_SubgroupID >> 1) * ivec2(32, @P@);
    if (any(greaterThanEqual(tile, size))) return;
    // Always an even column. If the width is odd, one column too many is written; the next pass sets it to nought again
    tile = min(tile, ivec2((size.x - 31) & ~1, size.y - @P@));
    uint across = uint(size.x + 2), from = uint(tile.y) * across + uint(tile.x);
    uint line = across * @U@u, to = uint(tile.y + 1) * line + uint(tile.x + 1) * @U@u;

    uint reads[@P2@], writes[@P@];          // addresses first: no sum is to stand between loads and stores, see "always"
    EACH(y, @P2@) reads[y] = from + y * across;
    EACH(p, @P@) writes[p] = to + p * line;
    CUT;

    MC sum[@P@][2][@N@];
    EACH(q, @N@) {
        coopMatLoad(sum[0][0][q], near, (6 * @N@ + q) * 32, 2, ROWS);
        EACH(p, @P@) EACH(s, 2) sum[p][s][q] = sum[0][0][q];
    }
    MA a[@P2@];
    EACH(y, @P2@) coopMatLoad(a[y], picture, reads[y], 2, ROWS);
    EACH(k, 3) EACH(s, 2) EACH(q, @N@) {
        MB b;
        coopMatLoad(b, near, ((s * 3 + k) * @N@ + q) * 32, 2, ROWS);
        EACH(p, @P@) sum[p][s][q] = coopMatMulAdd(a[p + k], b, sum[p][s][q]);
    }
    EACH(p, @P@) EACH(s, 2) { CUT; if (always) { EACH(q, @N@) coopMatStore(sum[p][s][q], layer, writes[p] + s * @U@ + q * @H@, @U@ * 2, ROWS); } }
}
