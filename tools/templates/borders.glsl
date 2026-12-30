//!DESC @NAME@ tensor (borders)
//!HOOK @HOOK@
//!BIND @HOOK@
//!BIND ARTCNN_STATE
//!BIND ARTCNN_LAYERS
//!SAVE ARTCNN_NOTHING
//!WIDTH @HOOK@.w @HOOK@.h + 2 +
//!HEIGHT 1
//!COMPONENTS 1
//!COMPUTE 32 1 32 1
//!WHEN @WHEN@
// Every layer has one pixel of noughts around it. They are written anew for every picture, as its size may have changed. And two small
// products are calculated here and compared with what has to come out: if they are wrong, the last pass leaves the picture alone.
@COMMON@

shared F left[256];
shared F right[256];
shared F start[256];
shared F result[256];
shared uint wrong;

int l(int row, int k) { return (row * 3 + k * 5) % 7 - 3; }
int r(int k, int col) { return (k + col * 2) % 5 - 2; }

void check(int cols) {
    int i = int(gl_LocalInvocationIndex);
    for (int n = i; n < 16 * cols; n += 32) {
        int row = n / cols, col = n % cols, sum = row - col;
        for (int k = 0; k < 16; k++) sum += l(row, k) * r(k, col);
        if (result[n] != F(sum)) atomicOr(wrong, 1u);
    }
}

void trial() {
    int i = int(gl_LocalInvocationIndex);
    if (i == 0) wrong = 0u;
    for (int n = i; n < 256; n += 32) { left[n] = F(l(n / 16, n % 16)); right[n] = F(r(n / 16, n % 16)); start[n] = F(n / 16 - n % 16); }
    barrier();
    MATRIX(16, gl_MatrixUseA) a;
    MATRIX(16, gl_MatrixUseB) b;
    MATRIX(16, gl_MatrixUseAccumulator) c;
    coopMatLoad(a, left, 0, 16, ROWS);
    coopMatLoad(b, right, 0, 16, ROWS);
    coopMatLoad(c, start, 0, 16, ROWS);
    coopMatStore(coopMatMulAdd(a, b, c), result, 0, 16, ROWS);
    barrier();
    check(16);
    barrier();
    MATRIX(8, gl_MatrixUseB) d;
    MATRIX(8, gl_MatrixUseAccumulator) e;
    coopMatLoad(d, right, 0, 16, ROWS);
    coopMatLoad(e, start, 0, 16, ROWS);
    coopMatStore(coopMatMulAdd(a, d, e), result, 0, 8, ROWS);
    barrier();
    check(8);
    barrier();
    if (i == 0) state.x = wrong == 0u ? 1u : 0u;
}

void hook() {
    uvec4 now = state;
    if (now.y != 0u) return;
    always = now.w > 0u;
    if (gl_WorkGroupID.x == 0u) {
        if (gl_SubgroupSize == 32u) trial();
        else if (gl_LocalInvocationIndex == 0u) state.x = 0u;
    }
    ivec2 size = ivec2(now.zw) + 2;
    int i = int(gl_GlobalInvocationID.x);
    if (i >= size.x + size.y - 2) return;
    int one = i < size.x ? i : (i - size.x + 1) * size.x, two = i < size.x ? one + (size.y - 1) * size.x : one + size.x - 1;
    one *= @U@; two *= @U@;
    [[dont_unroll]] for (int n = 0; n < @LAYERS@ * @U@; n++) {
        CUT;
        if (always) { layer[one] = @ELEMENT@(0u); layer[two] = @ELEMENT@(0u); }
        CUT;
        int step = n % @U@ == @U@ - 1 ? size.x * size.y * @U@ - @U@ + 1 : 1;
        one += step; two += step;
    }
}
