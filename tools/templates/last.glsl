//!DESC @NAME@ tensor (last)
//!HOOK @HOOK@
//!BIND @HOOK@
//!BIND ARTCNN_WEIGHTS
//!BIND ARTCNN_STATE
//!BIND ARTCNN_LAYERS
//!WIDTH @HOOK@.w 2 *
//!HEIGHT @HOOK@.h 2 *
//!COMPONENTS 4
//!COMPUTE @ACROSS@ @DOWN@ @THREADS@ 1
//!WHEN @WHEN@
// The last convolution, @C@ channels -> four pixels: they come out where they belong. A warp calculates 16x8 pixels, 32x16 of the result.
//UNROLL
@COMMON@
#define MA MATRIX(16, gl_MatrixUseA)
#define MB MATRIX(8, gl_MatrixUseB)
#define MC MATRIX(8, gl_MatrixUseAccumulator)

shared uvec4 near[@OWN@];             // the weights, see the other passes
shared uvec2 result[@WARPS@ * 512];

// The cards or drivers that cannot do it: the picture as it was, only larger
void plain() {
    for (uint i = gl_LocalInvocationIndex; i < @ACROSS@u * @DOWN@u; i += gl_WorkGroupSize.x) {
        vec2 p = vec2(gl_WorkGroupID.xy * uvec2(@ACROSS@u, @DOWN@u) + uvec2(i % @ACROSS@u, i / @ACROSS@u));
        imageStore(out_image, ivec2(p), @HOOK@_tex((p + 0.5) / vec2(imageSize(out_image))));
    }
}

void hook() {
    uvec4 now = state;
    if (gl_SubgroupSize != 32u || now.x != 1u) { plain(); return; }
    always = now.x < 77u;
    if (always) { for (uint i = gl_LocalInvocationIndex; i < @OWN@u; i += gl_WorkGroupSize.x) near[i] = weight[@START@ + i]; }
    if (gl_WorkGroupID.xy == uvec2(0u) && gl_LocalInvocationIndex == 0u) state.y = 1u;      // from now on the layers belong to the picture
    barrier();
    ivec2 size = ivec2(now.zw);
    ivec2 tile = ivec2(gl_WorkGroupID.xy) * ivec2(@ACROSS@, @DOWN@) / 2 + ivec2(gl_SubgroupID % (@ACROSS@u / 32u), gl_SubgroupID / (@ACROSS@u / 32u)) * ivec2(16, 8);
    if (any(greaterThanEqual(tile, size))) return;
    tile = min(tile, size - ivec2(16, 8));
    uint line = uint(size.x + 2) * @U@u, from = @FROM@u * line * uint(size.y + 2) + uint(tile.y) * line + uint(tile.x) * @U@u, mine = gl_SubgroupID * 512u;
    uint reads[10];                         // addresses first: no sum is to stand between loads and stores, see "always"
    EACH(y, 10) reads[y] = from + y * line;
    CUT;

    MC sum[8][2];
    EACH(q, 2) { coopMatLoad(sum[0][q], near, (18 * @N@ + q) * 16, 1, ROWS); EACH(p, 8) sum[p][q] = sum[0][q]; }
    EACH(x, 3) EACH(h, @N@) {
        MA a[10];
        EACH(y, 10) coopMatLoad(a[y], layer, reads[y] + x * @U@ + h * @H@, @U@, ROWS);
        EACH(k, 3) EACH(q, 2) {
            MB b;
            coopMatLoad(b, near, (((x * @N@ + h) * 3 + k) * 2 + q) * 16, 1, ROWS);
            EACH(p, 8) sum[p][q] = coopMatMulAdd(a[p + k], b, sum[p][q]);
        }
    }
    CUT;
    // Row i of a matrix has the pixels 2i and 2i + 1 of a line of the result
    if (always) { EACH(p, 8) EACH(q, 2) coopMatStore(sum[p][q], result, mine + (p * 2 + q) * 32, 2, ROWS); }
    subgroupBarrier();
    ivec2 to = tile * 2 + ivec2(gl_SubgroupInvocationID, 0);
    [[dont_unroll]] for (uint i = mine + gl_SubgroupInvocationID; i < mine + 512u; i += 32u) {
        CUT;
        uvec2 two;
        if (always) two = result[i]; else two = uvec2(0u);
        CUT;
        vec4 v = vec4(unpackHalf2x16(two.x), unpackHalf2x16(two.y));
        v = clamp(@RESULT@, 0.0, 1.0);
        CUT;
        if (always) imageStore(out_image, to, v);
        CUT;
        to.y++;
    }
}
