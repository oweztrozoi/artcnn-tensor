//!DESC @NAME@ tensor (@STEP@ @WHAT@)
//!HOOK @HOOK@
//!BIND @HOOK@
//!BIND ARTCNN_WEIGHTS
//!BIND ARTCNN_STATE
//!BIND ARTCNN_LAYERS
//!SAVE ARTCNN_NOTHING
//!WIDTH @HOOK@.w 31 + @HOOK@.w 31 + 32 % - 32 / 64 * 63 - @PASS@ +
//!HEIGHT @HOOK@.h @DOWN@ + 1 - @HOOK@.h @DOWN@ + 1 - @DOWN@ % - @DOWN@ /
//!COMPONENTS 1
//!COMPUTE 64 1 640 1
//!WHEN @WHEN@
// A convolution 64 -> 64 with what comes after it: the activation, or another layer that is added. Winograd's F(2x2, 3x3): 16 blocks of 2x2
// pixels at a time are taken apart into 16 "frequencies", in each of which the channels are multiplied by a matrix of weights, and put
// together again. That is 2.25 times fewer products than directly.
// A group goes down a column 32 pixels wide, two rows (a batch) after the other, @DOWN@ rows in all. Its 20 warps of 32 threads have
// different roles, and work side by side in steps from one barrier to the next. A step deals with 16 of the 64 channels, four steps make a batch:
//   warps  0..15  "product": each holds the weights of one frequency in its registers for as long as the group lives
//   warps 16, 17  "forward": 8 of the 16 blocks each. Rows 1, 2 of the batch are fetched one step ahead, rows -1, 0 are still in the registers
//                 from the batch before; pixels of the block beside come from other threads by shuffle
//   warps 18, 19  "inverse": 8 blocks each, 16 channels a step, one round (of four steps) behind
// The text is the same for all of these passes, so that they are compiled only once: which one it is, it learns from the width of the
// picture it is to write (and does not write).
//UNROLL
@COMMON@
#extension GL_KHR_shader_subgroup_shuffle : require
#define MA MATRIX(16, gl_MatrixUseA)
#define MB MATRIX(16, gl_MatrixUseB)
#define MC MATRIX(16, gl_MatrixUseAccumulator)
#define F4 f16vec4

// Layer that is read, written, added, and whether one is added
const uvec4 passes[@PASSES@] = uvec4[](@TABLE@);

// Matrices of 16 blocks (rows) x 16 channels: what goes into the products, 2 x 16 frequencies, then what comes out, 4 x 16. 48 KiB, all there is
shared uvec2 between[6144];
const uint OUT = 2048u, QUARTER = 1024u, ONE = 64u;

F4 half4(uvec2 v) { return F4(unpackFloat2x16(v.x), unpackFloat2x16(v.y)); }
uvec2 bits(F4 v) { return uvec2(packFloat2x16(v.xy), packFloat2x16(v.zw)); }

// In the other branch of "always": what was in these variables before is not needed any more. Else they would take up registers
#define NONE uvec2(0u)

struct Place { uint line, first, from, to, add, below; int batch, batches, column; };
Place at;

uint row(int batch, int y) { return min(uint(batch * 2 + y), at.below) * at.line + at.first; }      // row y - 1 of a batch in a layer (there is one above the picture)

void forward(uint z) {
    uint i = gl_SubgroupInvocationID, j = i & 3u, mine = z * 32u + i, here = mine / 4u * 32u + j;
    bool left = i < 4u, right = i >= 28u;
    uint before = left ? i : i - 4u, after = right ? i : i + 4u, giver[4];
    EACH(y, 4) giver[y] = j + (right ? 4u : 0u) + 8 * y;
    // The pixels beside the eight blocks: 4 rows x 2 sides x 4 parts are one fetch for each thread
    uint side = z * 256u + (i >> 2 & 1u) * 272u + j - 16u;
    uvec2 old[4][2][2], ahead[2][2], sides;
    EACH(h, 4) EACH(y, 2) EACH(x, 2) old[h][y][x] = layer[at.from + row(at.batch, y) + here + 16 * x + 4 * h];
    EACH(y, 2) EACH(x, 2) ahead[y][x] = layer[at.from + row(at.batch, y + 2) + here + 16 * x];
    sides = layer[at.from + row(at.batch, int(i >> 3)) + side];
    [[dont_unroll]] for (int b = at.batch; b <= at.batch + at.batches; b++) {
        EACH(h, 4) {
            uvec2 p[4][2];
            uvec2 edge = sides;
            EACH(x, 2) { p[0][x] = old[h][0][x]; p[1][x] = old[h][1][x]; p[2][x] = ahead[0][x]; p[3][x] = ahead[1][x]; old[h][0][x] = ahead[0][x]; old[h][1][x] = ahead[1][x]; }
            int next = h < 3 ? b : b + 1, part = (h + 1) % 4 * 4;
            uint r2 = row(next, 2), r3 = row(next, 3), rs = row(next, int(i >> 3));
            CUT;
            EACH(x, 2) { ahead[0][x] = layer[at.from + r2 + here + 16 * x + part]; ahead[1][x] = layer[at.from + r3 + here + 16 * x + part]; }
            sides = layer[at.from + rs + side + part];
            CUT;
            uvec2 e[4], l[4], r[4];
            if (always) {
                EACH(y, 4) e[y] = subgroupShuffle(edge, giver[y]);
                EACH(y, 4) l[y] = subgroupShuffle(p[y][1], before);
                EACH(y, 4) r[y] = subgroupShuffle(p[y][0], after);
            } else { EACH(y, 4) { e[y] = NONE; l[y] = NONE; r[y] = NONE; } }
            CUT;
            F4 d[4][4];
            EACH(y, 4) { d[y][0] = half4(left ? e[y] : l[y]); d[y][1] = half4(p[y][0]); d[y][2] = half4(p[y][1]); d[y][3] = half4(right ? e[y] : r[y]); }
            EACH(n, 4) {
                int fx = n == 0 ? 0 : n == 1 ? 3 : n - 1;
                F4 t[4];
                EACH(y, 4) t[y] = fx == 0 ? d[y][0] - d[y][2] : fx == 1 ? d[y][1] + d[y][2] : fx == 2 ? d[y][2] - d[y][1] : d[y][3] - d[y][1];
                uvec2 v0 = bits(t[0] - t[2]), v1 = bits(t[1] + t[2]), v2 = bits(t[2] - t[1]), v3 = bits(t[3] - t[1]);
                uint to = uint(h & 1) * QUARTER + uint(fx) * 4u * ONE + mine;
                CUT;
                if (always) { between[to] = v0; between[to + ONE] = v1; between[to + 2u * ONE] = v2; between[to + 3u * ONE] = v3; }
                CUT;
            }
            barrier();
        }
    }
    barrier();
}

void product(uint own) {
    uint f = gl_SubgroupID;
    MB w[4][4];
    MC sum[4], done[4];
    EACH(h, 4) EACH(q, 4) coopMatLoad(w[h][q], weight, own + (f * 16u + h * 4 + q) * 32u, 2, ROWS);
    EACH(q, 4) sum[q] = MC(F(0.0));
    [[dont_unroll]] for (int b = 0; b <= at.batches; b++) {
        MA a;
        coopMatLoad(a, between, QUARTER + f * ONE, 4, ROWS);
        EACH(q, 4) done[q] = coopMatMulAdd(a, w[3][q], sum[q]);
        EACH(q, 3) coopMatStore(done[q], between, OUT + q * QUARTER + f * ONE, 4, ROWS);
        barrier();
        EACH(h, 3) {
            coopMatLoad(a, between, (h & 1) * QUARTER + f * ONE, 4, ROWS);
            if (h == 0) coopMatStore(done[3], between, OUT + 3 * QUARTER + f * ONE, 4, ROWS);
            EACH(q, 4) sum[q] = h == 0 ? coopMatMulAdd(a, w[0][q], MC(F(0.0))) : coopMatMulAdd(a, w[h][q], sum[q]);
            barrier();
        }
    }
    barrier();
}

void inverse(uint z, uint own, const bool adds) {
    uint i = gl_SubgroupInvocationID, j = i & 3u, mine = z * 32u + i, here = mine / 4u * 32u + j;
    uvec2 bias[4], ahead[2][2];
    EACH(q, 4) { uvec4 v = weight[own + 8192u + q * 2 + (j >> 1)]; bias[q] = (j & 1u) == 0u ? v.xy : v.zw; }
    // The last column is moved to the left, so that it ends with the picture. What the one before it has, it does not write again
    int x0 = min(at.column * 32, int(at.line / 16u) - 34) + int(mine / 4u) * 2;
    bvec2 inside = bvec2(x0 >= at.column * 32, x0 + 1 >= at.column * 32);
    barrier();
    [[dont_unroll]] for (int p = 0; p < (at.batches + 1) * 4; p++) {
        int q = p & 3, b = at.batch + (p >> 2) - 1;
        uvec2 was[2][2];
        EACH(x, 2) EACH(y, 2) was[x][y] = ahead[x][y];
        if (adds) {
            int bn = at.batch + (p + 1 >> 2) - 1;
            uint part = uint(p + 1 & 3) * 4u, r1 = row(max(bn, 0), 1), r2 = row(max(bn, 0), 2);
            EACH(x, 2) { ahead[x][0] = layer[at.add + r1 + here + 16 * x + part]; ahead[x][1] = layer[at.add + r2 + here + 16 * x + part]; }
        }
        F4 lift = half4(q < 2 ? (q == 0 ? bias[0] : bias[1]) : (q == 2 ? bias[2] : bias[3]));
        uint from = OUT + uint(q) * QUARTER + mine;
        CUT;
        uvec2 got[16];
        if (always) { EACH(f, 16) got[f] = between[from + f * ONE]; }
        else { EACH(f, 16) got[f] = NONE; }
        CUT;
        F4 v[2][2];
        EACH(fx, 4) {
            F4 a = half4(got[fx * 4]), c = half4(got[fx * 4 + 1]), d = half4(got[fx * 4 + 2]), e = half4(got[fx * 4 + 3]);
            if (fx == 1) c += lift;                              // frequency (1, 1) goes into all four pixels
            F4 y0 = a + (c + d), y1 = (c - d) + e;
            if (fx == 0) { v[0][0] = y0; v[0][1] = y1; }
            if (fx == 1) { v[0][0] += y0; v[0][1] += y1; v[1][0] = y0; v[1][1] = y1; }
            if (fx == 2) { v[0][0] += y0; v[0][1] += y1; v[1][0] -= y0; v[1][1] -= y1; }
            if (fx == 3) { v[1][0] += y0; v[1][1] += y1; }
        }
        if (adds) { EACH(x, 2) EACH(y, 2) v[x][y] += half4(was[x][y]); }
        else {                                                   // x / (1 + exp(-x)) = x (tanh(x / 2) / 2 + 1 / 2)
            F4 t[2][2];
            EACH(x, 2) EACH(y, 2) t[x][y] = v[x][y] * F(0.5);
            CUT;
            if (always) { EACH(x, 2) EACH(y, 2) t[x][y] = tanh(t[x][y]); }
            else { EACH(x, 2) EACH(y, 2) t[x][y] = F4(0.0); }
            CUT;
            EACH(x, 2) EACH(y, 2) v[x][y] *= fma(t[x][y], F4(0.5), F4(0.5));
        }
        // What must not be written becomes noughts on the border above the picture
        uint place[2][2];
        uvec2 value[2][2];
        EACH(x, 2) EACH(y, 2) {
            uint r = uint(b * 2 + y + 1);
            bool good = p >= 4 && r < at.below && inside[x];
            place[x][y] = at.to + (good ? r * at.line : 0u) + at.first + here + 16 * x + uint(q) * 4u;
            value[x][y] = good ? bits(v[x][y]) : uvec2(0u);
        }
        CUT;
        EACH(x, 2) EACH(y, 2) layer[place[x][y]] = value[x][y];
        barrier();
    }
}

void hook() {
    uvec4 now = state;
    if (gl_SubgroupSize != 32u || now.y != 0u) return;
    always = now.x < 77u;
    ivec2 size = ivec2(now.zw);
    int number = imageSize(out_image).x + 63 - (size.x + 31) / 32 * 64;
    uvec4 layers = passes[number];
    at.line = uint(size.x + 2) * 16u;
    uint all_ = at.line * uint(size.y + 2), own = @START@u + uint(number) * @OWN@u;
    at.from = layers.x * all_; at.to = layers.y * all_; at.add = layers.z * all_;
    at.below = uint(size.y + 1);                                     // the last row of a layer
    at.column = int(gl_WorkGroupID.x);
    at.batch = int(gl_WorkGroupID.y) * @DOWN@ / 2;
    at.batches = min(@DOWN@ / 2, (size.y + 1) / 2 - at.batch);
    if (at.column * 32 >= size.x || at.batches <= 0) return;
    at.first = uint(min(at.column * 32, size.x - 32) + 1) * 16u;
    if (gl_SubgroupID < 16u) product(own);
    else if (gl_SubgroupID < 18u) forward(gl_SubgroupID - 16u);
    else if (layers.w != 0u) inverse(gl_SubgroupID - 18u, own, true);
    else inverse(gl_SubgroupID - 18u, own, false);
}
