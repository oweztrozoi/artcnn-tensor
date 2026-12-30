//!DESC @NAME@ tensor (picture)
//!HOOK @HOOK@
//!BIND @HOOK@
//!BIND ARTCNN_STATE
//!BIND ARTCNN_PICTURE
//!SAVE ARTCNN_NOTHING
//!WIDTH @HOOK@.w 2 +
//!HEIGHT @HOOK@.h 2 +
//!COMPONENTS 1
//!COMPUTE 16 8 16 8
//!WHEN @WHEN@
// Keeps the picture, with one pixel of noughts around it. The buffers stay as they are from one picture to the next: if it is exactly the same
// one again (a pause, or only the controls above it have moved), the layers are still right and the passes in the middle have nothing to do.
// state: do the tensor cores calculate as they should | are the layers those of this picture | its width, height
void hook() {
    ivec2 size = ivec2(@HOOK@_size + 0.5), at = ivec2(gl_GlobalInvocationID.xy), p = at - 1;
    if (any(greaterThanEqual(at, size + 2))) return;
    bool inside = all(greaterThanEqual(p, ivec2(0))) && all(lessThan(p, size));
    vec3 v = inside ? @HOOK@_mul * @INPUT@ : vec3(0.0);
    uvec2 now = uvec2(packHalf2x16(v.xy), packHalf2x16(vec2(v.z, 0.0)));
    int i = at.y * (size.x + 2) + at.x;
    if (picture[i] != now) { picture[i] = now; state.y = 0u; }
    // The size is written by one thread, and after the other thing: who already sees the new one may rely on it
    if (at == ivec2(0) && state.zw != uvec2(size)) { state.y = 0u; memoryBarrierBuffer(); state.zw = uvec2(size); }
}
