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
// A convolution @C@ -> @C@ with what comes after it: the activation, or another layer that is added. A warp of 32 threads calculates 16x@P@ pixels.
// The text is the same for all of these passes, so that they are compiled only once: which one it is, it learns from the width of the
// picture it is to write (and does not write).
//UNROLL
@COMMON@
#define MA MATRIX(16, gl_MatrixUseA)
#define MB MATRIX(16, gl_MatrixUseB)
#define MC MATRIX(16, gl_MatrixUseAccumulator)

// Layer that is read, written, added, and whether one is added
const uvec4 passes[@PASSES@] = uvec4[](@TABLE@);
// The weights of this pass are too many to lie in shared memory all at once. They come in @SECTIONS@ parts, one for each column of the
// convolution and 16 of the input channels: one part is worked with while the next one is fetched.
const uint PART = @PART@u;
shared uvec4 near[PART * 2u];

void fetch(uint number, uint part) {
    uint to = (part & 1u) * PART, from = @START@u + number * @OWN@u + part * PART;
    CUT;
    if (always) { for (uint i = gl_LocalInvocationIndex; i < PART; i += gl_WorkGroupSize.x) near[to + i] = weight[from + i]; }
    CUT;
}

void hook() {
    uvec4 now = state;
    if (gl_SubgroupSize != 32u || now.y != 0u) return;
    always = now.x < 77u;
    ivec2 size = ivec2(now.zw);
    int number = imageSize(out_image).x + 63 - (size.x + @ACROSS@ - 1) / @ACROSS@ * 64;
    ivec2 tile = ivec2(gl_WorkGroupID.xy) * ivec2(@ACROSS@, @DOWN@) + ivec2(gl_SubgroupID % (@ACROSS@u / 16u), gl_SubgroupID / (@ACROSS@u / 16u)) * ivec2(16, @P@);
    bool work = all(lessThan(tile, size));                      // the others calculate too, but nothing new
    tile = min(tile, size - ivec2(16, @P@));
    uvec4 at = passes[number];
    uint line = uint(size.x + 2) * @U@u, all_ = line * uint(size.y + 2), here = uint(tile.y) * line + uint(tile.x + 1) * @U@u, from = at.x * all_ + here;

    uint reads[@P2@], writes[@P@], adds[@P@];       // addresses first: no sum is to stand between loads and stores, see "always"
    EACH(y, @P2@) reads[y] = from + y * line - @U@u;
    EACH(p, @P@) { writes[p] = at.y * all_ + here + line + p * line; adds[p] = at.z * all_ + here + line + p * line; }

    fetch(uint(number), 0u);
    MC sum[@P@][@N@];
    EACH(q, @N@) {
        coopMatLoad(sum[0][q], weight, @START@ + number * @OWN@ + (9 * @N@ * @N@ + q) * 32, 2, ROWS);
        EACH(p, @P@) sum[p][q] = sum[0][q];
    }
    [[dont_unroll]] for (uint part = 0u; part < @SECTIONS@u; part++) {
        barrier();
        if (part + 1u < @SECTIONS@u) fetch(uint(number), part + 1u);
        uint first = part % @N@u * @H@u + part / @N@u * @U@u, b0 = (part & 1u) * PART;
        uint now_[@P2@];
        EACH(y, @P2@) now_[y] = reads[y] + first;
        CUT;
        MA a[@P2@];
        EACH(y, @P2@) coopMatLoad(a[y], layer, now_[y], @U@, ROWS);
        EACH(k, 3) EACH(q, @N@) {
            MB b;
            coopMatLoad(b, near, b0 + (k * @N@ + q) * 32, 2, ROWS);
            EACH(p, @P@) sum[p][q] = coopMatMulAdd(a[p + k], b, sum[p][q]);
        }
    }
    if (!work) return;
    CUT;
    // "done" is a copy, as the elements of a matrix whose elements are asked for one by one lie apart in the registers, for as long as it lives
    EACH(p, @P@) {
        MC done[@N@], t[@N@];
        EACH(q, @N@) done[q] = sum[p][q];
        if (at.w == 0u) {                                        // x / (1 + exp(-x)) = x (tanh(x / 2) / 2 + 1 / 2)
            EACH(q, @N@) t[q] = done[q] * F(0.5);
            CUT;
            if (always) { EACH(q, @N@) [[unroll]] for (int i = 0; i < t[q].length(); i++) t[q][i] = tanh(t[q][i]); }
            else { EACH(q, @N@) t[q] = MC(F(0.0)); }
            CUT;
            EACH(q, @N@) [[unroll]] for (int i = 0; i < t[q].length(); i++) done[q][i] *= fma(t[q][i], F(0.5), F(0.5));
        } else {
            if (always) { EACH(q, @N@) coopMatLoad(t[q], layer, adds[p] + q * @H@, @U@, ROWS); }
            else { EACH(q, @N@) t[q] = MC(F(0.0)); }
            CUT;
            EACH(q, @N@) done[q] = done[q] + t[q];
        }
        CUT;
        if (always) { EACH(q, @N@) coopMatStore(done[q], layer, writes[p] + q * @H@, @U@, ROWS); }
        CUT;
    }
}
