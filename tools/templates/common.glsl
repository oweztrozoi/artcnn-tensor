#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_control_flow_attributes : require
#pragma use_vulkan_memory_model
#define F float16_t
#define MATRIX(cols, use) coopmat<F, gl_ScopeSubgroup, 16, cols, use>
#define ROWS gl_CooperativeMatrixLayoutRowMajor
// Nothing is moved across it. Costs next to nothing
#define CUT controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease)
// What waits for memory, for a function or for other threads stands behind the condition "always", which is always true, but the compiler
// cannot know. A driver was seen to keep operands of additions in a short-lived cache across such an instruction, and to add up rubbish
// now and then; it does not do so from one block of the program to the next.
bool always;
