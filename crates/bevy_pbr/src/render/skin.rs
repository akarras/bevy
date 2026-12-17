use core::{
    mem::{self, size_of},
    ops::Range,
};

use bevy_asset::{prelude::AssetChanged, Assets};
use bevy_camera::visibility::ViewVisibility;
use bevy_ecs::prelude::*;
use bevy_math::Mat4;
use bevy_mesh::skinning::{SkinnedMesh, SkinnedMeshInverseBindposes};
use bevy_render::render_resource::{Buffer, BufferDescriptor};
use bevy_render::settings::WgpuLimits;
use bevy_render::sync_world::{MainEntity, MainEntityHashMap};
use bevy_render::{
    batching::NoAutomaticBatching,
    render_resource::BufferUsages,
    renderer::{RenderDevice, RenderQueue},
    Extract,
};
use bevy_transform::prelude::GlobalTransform;
use offset_allocator::{Allocation, Allocator};
use tracing::error;

/// Maximum number of joints supported for skinned meshes.
///
/// It is used to allocate buffers.
/// The correctness of the value depends on the GPU/platform.
/// The current value is chosen because it is guaranteed to work everywhere.
/// To allow for bigger values, a check must be made for the limits
/// of the GPU at runtime, which would mean not using consts anymore.
pub const MAX_JOINTS: usize = 256;

/// The total number of joints we support.
///
/// This is 256 GiB worth of joint matrices, which we will never hit under any
/// reasonable circumstances.
const MAX_TOTAL_JOINTS: u32 = 1024 * 1024 * 1024;

/// The number of joints that we allocate at a time.
///
/// Some hardware requires that uniforms be allocated on 256-byte boundaries, so
/// we need to allocate 4 64-byte matrices at a time to satisfy alignment
/// requirements.
const JOINTS_PER_ALLOCATION_UNIT: u32 = (256 / size_of::<Mat4>()) as u32;

/// Coalesce dirty joint ranges separated by at most this many matrices
/// (4 matrices = 256 bytes) to reduce the number of GPU buffer writes.
const DIRTY_RANGE_MERGE_GAP: usize = 4;

/// The location of the first joint matrix in the skin uniform buffer.
#[derive(Clone, Copy)]
pub struct SkinByteOffset {
    /// The byte offset of the first joint matrix.
    pub byte_offset: u32,
}

impl SkinByteOffset {
    /// Index to be in address space based on the size of a skin uniform.
    const fn from_index(index: usize) -> Self {
        SkinByteOffset {
            byte_offset: (index * size_of::<Mat4>()) as u32,
        }
    }

    /// Returns this skin index in elements (not bytes).
    ///
    /// Each element is a 4x4 matrix.
    pub fn index(&self) -> u32 {
        self.byte_offset / size_of::<Mat4>() as u32
    }
}

/// The GPU buffers containing joint matrices for all skinned meshes.
///
/// This is double-buffered: we store the joint matrices of each mesh for the
/// previous frame in addition to those of each mesh for the current frame. This
/// is for motion vector calculation. Every frame, we swap buffers and overwrite
/// the joint matrix buffer from two frames ago with the data for the current
/// frame.
///
/// Notes on implementation: see comment on top of the `extract_skins` system.
#[derive(Resource)]
pub struct SkinUniforms {
    /// The CPU-side buffer that stores the joint matrices for skinned meshes in
    /// the current frame.
    pub current_staging_buffer: Vec<Mat4>,
    /// The GPU-side buffer that stores the joint matrices for skinned meshes in
    /// the current frame.
    pub current_buffer: Buffer,
    /// The GPU-side buffer that stores the joint matrices for skinned meshes in
    /// the previous frame.
    pub prev_buffer: Buffer,
    /// The offset allocator that manages the placement of the joints within the
    /// [`Self::current_buffer`].
    allocator: Allocator,
    /// Allocation information that we keep about each skin.
    skin_uniform_info: MainEntityHashMap<SkinUniformInfo>,
    /// The total number of joints in the scene.
    ///
    /// We use this as part of our heuristic to decide whether to use
    /// fine-grained change detection.
    total_joints: usize,
    /// Joint index ranges in [`Self::current_staging_buffer`] dirtied during
    /// this frame's [`extract_skins`].
    current_dirty_ranges: Vec<Range<usize>>,
    /// Joint index ranges dirtied during the previous frame's [`extract_skins`].
    ///
    /// Because [`Self::current_buffer`] and [`Self::prev_buffer`] swap each
    /// frame in [`prepare_skins`], the buffer that becomes `current_buffer`
    /// after the swap is two frames behind and must receive both the previous
    /// frame's and the current frame's dirty updates.
    prev_dirty_ranges: Vec<Range<usize>>,
    /// Persistent scratch buffer used by [`prepare_skins`] to sort and coalesce
    /// dirty joint ranges without per-frame allocations.
    upload_ranges: Vec<Range<usize>>,
    /// Skins added or reallocated during the current frame's [`extract_skins`].
    ///
    /// These skins do not yet have valid previous-frame joint matrices at their
    /// current slot in [`Self::prev_buffer`].
    newly_added_skins: Vec<MainEntity>,
    /// Skins that transitioned from newly added on the previous frame to having
    /// valid previous-frame joint matrices on the current frame.
    newly_promoted_previous_skins: Vec<MainEntity>,
}

pub fn skin_uniforms_from_world(device: Res<RenderDevice>, mut commands: Commands) {
    let buffer_usages = (if skins_use_uniform_buffers(&device.limits()) {
        BufferUsages::UNIFORM
    } else {
        BufferUsages::STORAGE
    }) | BufferUsages::COPY_DST;

    // Create the current and previous buffer with the minimum sizes.
    //
    // These will be swapped every frame.
    let current_buffer = device.create_buffer(&BufferDescriptor {
        label: Some("skin uniform buffer"),
        size: MAX_JOINTS as u64 * size_of::<Mat4>() as u64,
        usage: buffer_usages,
        mapped_at_creation: false,
    });
    let prev_buffer = device.create_buffer(&BufferDescriptor {
        label: Some("skin uniform buffer"),
        size: MAX_JOINTS as u64 * size_of::<Mat4>() as u64,
        usage: buffer_usages,
        mapped_at_creation: false,
    });

    let res = SkinUniforms {
        current_staging_buffer: vec![],
        current_buffer,
        prev_buffer,
        allocator: Allocator::new(MAX_TOTAL_JOINTS),
        skin_uniform_info: MainEntityHashMap::default(),
        total_joints: 0,
        current_dirty_ranges: vec![],
        prev_dirty_ranges: vec![],
        upload_ranges: vec![],
        newly_added_skins: vec![],
        newly_promoted_previous_skins: vec![],
    };

    commands.insert_resource(res);
}

impl SkinUniforms {
    /// Returns the current offset in joints of the skin in the buffer.
    pub fn skin_index(&self, skin: MainEntity) -> Option<u32> {
        self.skin_uniform_info
            .get(&skin)
            .map(SkinUniformInfo::offset)
    }

    /// Returns the current offset in bytes of the skin in the buffer.
    pub fn skin_byte_offset(&self, skin: MainEntity) -> Option<SkinByteOffset> {
        self.skin_uniform_info.get(&skin).map(|skin_uniform_info| {
            SkinByteOffset::from_index(skin_uniform_info.offset() as usize)
        })
    }

    /// Returns an iterator over all skins in the scene.
    pub fn all_skins(&self) -> impl Iterator<Item = &MainEntity> {
        self.skin_uniform_info.keys()
    }

    /// Returns an iterator over skins that already existed at their current
    /// buffer slot on the previous frame and therefore have valid data in
    /// [`Self::prev_buffer`].
    pub fn skins_with_previous(&self) -> impl Iterator<Item = &MainEntity> {
        self.skin_uniform_info
            .iter()
            .filter_map(|(entity, info)| info.has_previous.then_some(entity))
    }

    /// Returns `true` if `skin` already existed at its current buffer slot on
    /// the previous frame.
    pub fn has_previous_skin(&self, skin: MainEntity) -> bool {
        self.skin_uniform_info
            .get(&skin)
            .is_some_and(|info| info.has_previous)
    }

    /// Returns skins added or reallocated during this frame's extraction.
    pub(crate) fn newly_added_skins(&self) -> &[MainEntity] {
        &self.newly_added_skins
    }

    /// Returns skins that gained valid previous-frame joint data on this frame.
    pub(crate) fn newly_promoted_previous_skins(&self) -> &[MainEntity] {
        &self.newly_promoted_previous_skins
    }
}

/// Allocation information about each skin.
struct SkinUniformInfo {
    /// The allocation of the joints within the [`SkinUniforms::current_buffer`].
    allocation: Allocation,
    /// The number of joints in this skin.
    joint_count: usize,
    /// Whether this skin already existed at this slot on the previous frame.
    has_previous: bool,
}

impl SkinUniformInfo {
    /// The offset in joints within the [`SkinUniforms::current_staging_buffer`].
    fn offset(&self) -> u32 {
        self.allocation.offset * JOINTS_PER_ALLOCATION_UNIT
    }
}

/// Returns true if skinning must use uniforms (and dynamic offsets) because
/// storage buffers aren't supported on the current platform.
pub fn skins_use_uniform_buffers(limits: &WgpuLimits) -> bool {
    bevy_render::storage_buffers_are_unsupported(limits)
}

/// Uploads the buffers containing the joints to the GPU.
pub fn prepare_skins(
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    uniform: ResMut<SkinUniforms>,
) {
    let uniform = uniform.into_inner();

    if uniform.current_staging_buffer.is_empty() {
        uniform.current_dirty_ranges.clear();
        uniform.prev_dirty_ranges.clear();
        return;
    }

    // Swap current and previous buffers.
    mem::swap(&mut uniform.current_buffer, &mut uniform.prev_buffer);

    // Resize the buffers if necessary. Include extra space equal to `MAX_JOINTS`
    // because we need to be able to bind a full uniform buffer's worth of data
    // if skins use uniform buffers on this platform.
    let needed_size = (uniform.current_staging_buffer.len() as u64 + MAX_JOINTS as u64)
        * size_of::<Mat4>() as u64;
    if uniform.current_buffer.size() < needed_size {
        let mut new_size = uniform.current_buffer.size();
        while new_size < needed_size {
            // 1.5× growth factor.
            new_size = (new_size + new_size / 2).next_multiple_of(4);
        }

        // Create the new buffers.
        let buffer_usages = if skins_use_uniform_buffers(&render_device.limits()) {
            BufferUsages::UNIFORM
        } else {
            BufferUsages::STORAGE
        } | BufferUsages::COPY_DST;
        uniform.current_buffer = render_device.create_buffer(&BufferDescriptor {
            label: Some("skin uniform buffer"),
            usage: buffer_usages,
            size: new_size,
            mapped_at_creation: false,
        });
        uniform.prev_buffer = render_device.create_buffer(&BufferDescriptor {
            label: Some("skin uniform buffer"),
            usage: buffer_usages,
            size: new_size,
            mapped_at_creation: false,
        });

        // We've created a new `prev_buffer` but we don't have the previous joint
        // data needed to fill it out correctly. Use the current joint data
        // instead.
        //
        // TODO: This is a bug - will cause motion blur to ignore joint movement
        // for one frame.
        let full_bytes = bytemuck::must_cast_slice(&uniform.current_staging_buffer[..]);
        render_queue.write_buffer(&uniform.prev_buffer, 0, full_bytes);
        render_queue.write_buffer(&uniform.current_buffer, 0, full_bytes);

        // Both buffers now match `current_staging_buffer`, so no pending dirty
        // ranges remain for the next frame.
        uniform.current_dirty_ranges.clear();
        uniform.prev_dirty_ranges.clear();
        return;
    }

    // Upload only the union of previous-frame and current-frame dirty ranges
    // into `uniform.current_buffer` (which holds two-frames-old data after the
    // swap). `uniform.prev_buffer` already contains last frame's data on GPU.
    let staging_len = uniform.current_staging_buffer.len();
    uniform.upload_ranges.clear();
    uniform
        .upload_ranges
        .extend(uniform.prev_dirty_ranges.iter().cloned());
    uniform
        .upload_ranges
        .extend(uniform.current_dirty_ranges.iter().cloned());

    if !uniform.upload_ranges.is_empty() {
        coalesce_dirty_ranges(&mut uniform.upload_ranges, staging_len, |merged_start, merged_end| {
            let byte_offset = (merged_start * size_of::<Mat4>()) as u64;
            render_queue.write_buffer(
                &uniform.current_buffer,
                byte_offset,
                bytemuck::must_cast_slice(
                    &uniform.current_staging_buffer[merged_start..merged_end],
                ),
            );
        });
    }

    // Carry this frame's dirty ranges into `prev_dirty_ranges` for next frame's
    // buffer swap, and clear `current_dirty_ranges` for the next extraction.
    mem::swap(
        &mut uniform.prev_dirty_ranges,
        &mut uniform.current_dirty_ranges,
    );
    uniform.current_dirty_ranges.clear();
}

// Notes on implementation:
// We define the uniform binding as an array<mat4x4<f32>, N> in the shader,
// where N is the maximum number of Mat4s we can fit in the uniform binding,
// which may be as little as 16kB or 64kB. But, we may not need all N.
// We may only need, for example, 10.
//
// If we used uniform buffers ‘normally’ then we would have to write a full
// binding of data for each dynamic offset binding, which is wasteful, makes
// the buffer much larger than it needs to be, and uses more memory bandwidth
// to transfer the data, which then costs frame time So @superdump came up
// with this design: just bind data at the specified offset and interpret
// the data at that offset as an array<T, N> regardless of what is there.
//
// So instead of writing N Mat4s when you only need 10, you write 10, and
// then pad up to the next dynamic offset alignment. Then write the next.
// And for the last dynamic offset binding, make sure there is a full binding
// of data after it so that the buffer is of size
// `last dynamic offset` + `array<mat4x4<f32>>`.
//
// Then when binding the first dynamic offset, the first 10 entries in the array
// are what you expect, but if you read the 11th you’re reading ‘invalid’ data
// which could be padding or could be from the next binding.
//
// In this way, we can pack ‘variable sized arrays’ into uniform buffer bindings
// which normally only support fixed size arrays. You just have to make sure
// in the shader that you only read the values that are valid for that binding.
pub fn extract_skins(
    skin_uniforms: ResMut<SkinUniforms>,
    skinned_meshes: Extract<Query<(Entity, &SkinnedMesh)>>,
    changed_skinned_meshes: Extract<
        Query<
            (Entity, &ViewVisibility, &SkinnedMesh),
            Or<(
                Changed<ViewVisibility>,
                Changed<SkinnedMesh>,
                AssetChanged<SkinnedMesh>,
            )>,
        >,
    >,
    skinned_mesh_inverse_bindposes: Extract<Res<Assets<SkinnedMeshInverseBindposes>>>,
    changed_transforms: Extract<Query<(Entity, &GlobalTransform), Changed<GlobalTransform>>>,
    joints: Extract<Query<&GlobalTransform>>,
    mut removed_skinned_meshes_query: Extract<RemovedComponents<SkinnedMesh>>,
) {
    let skin_uniforms = skin_uniforms.into_inner();

    // Skins added on the previous frame now have valid joint matrices in
    // `prev_buffer` (after this frame's swap in `prepare_skins`).
    skin_uniforms.newly_promoted_previous_skins.clear();
    for entity in skin_uniforms.newly_added_skins.drain(..) {
        if let Some(info) = skin_uniforms.skin_uniform_info.get_mut(&entity) {
            info.has_previous = true;
            skin_uniforms.newly_promoted_previous_skins.push(entity);
        }
    }

    // Find skins that have become visible or invisible on this frame. Allocate,
    // reallocate, or free space for them as necessary.
    add_or_delete_skins(
        skin_uniforms,
        &changed_skinned_meshes,
        &skinned_mesh_inverse_bindposes,
        &joints,
    );

    // Delete skins whose `SkinnedMesh` component was removed.
    for skinned_mesh_entity in removed_skinned_meshes_query.read() {
        // Only remove a skin if we didn't pick it up in `add_or_delete_skins`.
        // It's possible that a necessary component was removed and re-added in
        // the same frame.
        if !changed_skinned_meshes.contains(skinned_mesh_entity) {
            remove_skin(skin_uniforms, skinned_mesh_entity.into());
        }
    }

    // Extract changed joint transforms only for active (visible) skins.
    // If no `GlobalTransform` changed anywhere in the world, skip joint reads.
    if !skin_uniforms.skin_uniform_info.is_empty() && !changed_transforms.is_empty() {
        let SkinUniforms {
            ref mut current_staging_buffer,
            ref skin_uniform_info,
            ref mut current_dirty_ranges,
            ..
        } = *skin_uniforms;

        for (&skin_entity, info) in skin_uniform_info {
            // If we initialized the skin this frame, `add_skin` already populated
            // all its joints.
            if !info.has_previous {
                continue;
            }
            let Ok((_, skin)) = skinned_meshes.get(*skin_entity) else {
                continue;
            };
            extract_joints_for_skin(
                skin,
                info,
                current_staging_buffer,
                current_dirty_ranges,
                &skinned_mesh_inverse_bindposes,
                &changed_transforms,
            );
        }
    }
}

/// Searches for all skins that have become visible or invisible this frame and
/// allocations for them as necessary.
fn add_or_delete_skins(
    skin_uniforms: &mut SkinUniforms,
    changed_skinned_meshes: &Query<
        (Entity, &ViewVisibility, &SkinnedMesh),
        Or<(
            Changed<ViewVisibility>,
            Changed<SkinnedMesh>,
            AssetChanged<SkinnedMesh>,
        )>,
    >,
    skinned_mesh_inverse_bindposes: &Assets<SkinnedMeshInverseBindposes>,
    joints: &Query<&GlobalTransform>,
) {
    // Find every skinned mesh that changed one of (1) visibility; (2) joint
    // entities (part of `SkinnedMesh`); (3) the associated
    // `SkinnedMeshInverseBindposes` asset.
    for (skinned_mesh_entity, skinned_mesh_view_visibility, skinned_mesh) in changed_skinned_meshes
    {
        // Remove the skin if it existed last frame.
        let skinned_mesh_entity = MainEntity::from(skinned_mesh_entity);
        remove_skin(skin_uniforms, skinned_mesh_entity);

        // If the skin is invisible, we're done.
        if !(*skinned_mesh_view_visibility).get() {
            continue;
        }

        // Initialize the skin.
        add_skin(
            skinned_mesh_entity,
            skinned_mesh,
            skin_uniforms,
            skinned_mesh_inverse_bindposes,
            joints,
        );
    }
}

/// Extracts all changed joints for a single active skin and writes their
/// transforms into the CPU staging buffer, recording dirty joint ranges.
fn extract_joints_for_skin(
    skin: &SkinnedMesh,
    skin_uniform_info: &SkinUniformInfo,
    current_staging_buffer: &mut [Mat4],
    current_dirty_ranges: &mut Vec<Range<usize>>,
    skinned_mesh_inverse_bindposes: &Assets<SkinnedMeshInverseBindposes>,
    changed_transforms: &Query<(Entity, &GlobalTransform), Changed<GlobalTransform>>,
) {
    let Some(skinned_mesh_inverse_bindposes) =
        skinned_mesh_inverse_bindposes.get(&skin.inverse_bindposes)
    else {
        return;
    };

    let offset = skin_uniform_info.offset() as usize;
    let mut run_start: Option<usize> = None;
    let mut run_end: usize = 0;

    // Calculate and write in the new joint matrices, if they changed this frame.
    for (joint_index, (&joint, skinned_mesh_inverse_bindpose)) in skin
        .joints
        .iter()
        .zip(skinned_mesh_inverse_bindposes.iter())
        .enumerate()
    {
        // Skip if the global transform for this joint didn't change.
        let Ok((_, joint_transform)) = changed_transforms.get(joint) else {
            continue;
        };

        let buffer_index = offset + joint_index;
        let joint_matrix = joint_transform.affine() * *skinned_mesh_inverse_bindpose;
        current_staging_buffer[buffer_index] = joint_matrix;

        match run_start {
            Some(_) if buffer_index == run_end => {
                run_end = buffer_index + 1;
            }
            Some(start) => {
                current_dirty_ranges.push(start..run_end);
                run_start = Some(buffer_index);
                run_end = buffer_index + 1;
            }
            None => {
                run_start = Some(buffer_index);
                run_end = buffer_index + 1;
            }
        }
    }

    if let Some(start) = run_start {
        current_dirty_ranges.push(start..run_end);
    }
}

/// Allocates space for a new skin in the buffers, and populates its joints.
fn add_skin(
    skinned_mesh_entity: MainEntity,
    skinned_mesh: &SkinnedMesh,
    skin_uniforms: &mut SkinUniforms,
    skinned_mesh_inverse_bindposes: &Assets<SkinnedMeshInverseBindposes>,
    joints: &Query<&GlobalTransform>,
) {
    let joint_count = skinned_mesh.joints.len();

    // Allocate space for the joints.
    let Some(allocation) = skin_uniforms.allocator.allocate(
        joint_count.div_ceil(JOINTS_PER_ALLOCATION_UNIT as usize) as u32,
    ) else {
        error!(
            "Out of space for skin: {:?}. Tried to allocate space for {:?} joints.",
            skinned_mesh_entity, joint_count
        );
        return;
    };

    // Store that allocation.
    let skin_uniform_info = SkinUniformInfo {
        allocation,
        joint_count,
        has_previous: false,
    };

    let offset = skin_uniform_info.offset() as usize;
    if joint_count > 0 {
        let required_len = offset + joint_count;
        let old_len = skin_uniforms.current_staging_buffer.len();
        if old_len < required_len {
            skin_uniforms
                .current_staging_buffer
                .resize(required_len, Mat4::IDENTITY);
            let dirty_start = old_len.min(offset);
            skin_uniforms
                .current_dirty_ranges
                .push(dirty_start..required_len);
        } else {
            skin_uniforms
                .current_dirty_ranges
                .push(offset..required_len);
        }
    }

    let skinned_mesh_inverse_bindposes =
        skinned_mesh_inverse_bindposes.get(&skinned_mesh.inverse_bindposes);

    for (joint_index, &joint) in skinned_mesh.joints.iter().enumerate() {
        // Calculate the initial joint matrix.
        let skinned_mesh_inverse_bindpose =
            skinned_mesh_inverse_bindposes.and_then(|skinned_mesh_inverse_bindposes| {
                skinned_mesh_inverse_bindposes.get(joint_index)
            });
        let joint_matrix = match (skinned_mesh_inverse_bindpose, joints.get(joint)) {
            (Some(skinned_mesh_inverse_bindpose), Ok(transform)) => {
                transform.affine() * *skinned_mesh_inverse_bindpose
            }
            _ => Mat4::IDENTITY,
        };

        skin_uniforms.current_staging_buffer[offset + joint_index] = joint_matrix;
    }

    // Record the number of joints.
    skin_uniforms.total_joints += joint_count;

    skin_uniforms
        .skin_uniform_info
        .insert(skinned_mesh_entity, skin_uniform_info);
    skin_uniforms.newly_added_skins.push(skinned_mesh_entity);
}

/// Deallocates a skin and removes it from the [`SkinUniforms`].
fn remove_skin(skin_uniforms: &mut SkinUniforms, skinned_mesh_entity: MainEntity) {
    let Some(old_skin_uniform_info) = skin_uniforms.skin_uniform_info.remove(&skinned_mesh_entity)
    else {
        return;
    };

    // Free the allocation.
    skin_uniforms
        .allocator
        .free(old_skin_uniform_info.allocation);

    // Update the total number of joints.
    skin_uniforms.total_joints -= old_skin_uniform_info.joint_count;
}

// NOTE: The skinned joints uniform buffer has to be bound at a dynamic offset per
// entity and so cannot currently be batched on WebGL 2.
pub fn no_automatic_skin_batching(
    mut commands: Commands,
    query: Query<Entity, (With<SkinnedMesh>, Without<NoAutomaticBatching>)>,
    render_device: Res<RenderDevice>,
) {
    if !skins_use_uniform_buffers(&render_device.limits()) {
        return;
    }

    for entity in &query {
        commands.entity(entity).try_insert(NoAutomaticBatching);
    }
}

/// Sorts, clamps to `staging_len`, and merges dirty joint-matrix ranges separated by at most
/// [`DIRTY_RANGE_MERGE_GAP`], invoking `emit(start, end)` for each coalesced sub-range.
fn coalesce_dirty_ranges(
    ranges: &mut [Range<usize>],
    staging_len: usize,
    mut emit: impl FnMut(usize, usize),
) {
    ranges.sort_unstable_by_key(|r| r.start);
    let mut merged_start = 0usize;
    let mut merged_end = 0usize;
    for range in ranges.iter() {
        let start = range.start.min(staging_len);
        let end = range.end.min(staging_len);
        if start >= end {
            continue;
        }
        if merged_start == merged_end {
            merged_start = start;
            merged_end = end;
        } else if start <= merged_end.saturating_add(DIRTY_RANGE_MERGE_GAP) {
            merged_end = merged_end.max(end);
        } else {
            emit(merged_start, merged_end);
            merged_start = start;
            merged_end = end;
        }
    }
    if merged_start < merged_end {
        emit(merged_start, merged_end);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::Vec3;

    #[test]
    fn double_buffered_dirty_ranges_match_full_upload() {
        // Simulate double-buffered GPU buffers A and B across 4 frames with adds, updates,
        // skips, and removals.
        let mut gpu_current = vec![Mat4::ZERO; 64];
        let mut gpu_prev = vec![Mat4::ZERO; 64];
        let mut staging = vec![Mat4::ZERO; 64];
        let mut prev_dirty: Vec<Range<usize>> = Vec::new();
        let mut curr_dirty: Vec<Range<usize>> = Vec::new();
        let mut upload: Vec<Range<usize>> = Vec::new();

        let step = |staging: &[Mat4],
                    gpu_current: &mut Vec<Mat4>,
                    gpu_prev: &mut Vec<Mat4>,
                    prev_dirty: &mut Vec<Range<usize>>,
                    curr_dirty: &mut Vec<Range<usize>>,
                    upload: &mut Vec<Range<usize>>| {
            mem::swap(gpu_current, gpu_prev);
            upload.clear();
            upload.extend(prev_dirty.iter().cloned());
            upload.extend(curr_dirty.iter().cloned());
            coalesce_dirty_ranges(upload, staging.len(), |s, e| {
                gpu_current[s..e].copy_from_slice(&staging[s..e]);
            });
            mem::swap(prev_dirty, curr_dirty);
            curr_dirty.clear();
        };

        // Frame 1: add skin A at [0..4] and skin B at [40..44] (separated > merge gap).
        for i in 0..4 {
            staging[i] = Mat4::from_scale(Vec3::splat((i + 1) as f32));
        }
        for i in 40..44 {
            staging[i] = Mat4::from_scale(Vec3::splat((i + 1) as f32));
        }
        curr_dirty.push(0..4);
        curr_dirty.push(40..44);
        let frame1 = staging.clone();
        step(
            &staging,
            &mut gpu_current,
            &mut gpu_prev,
            &mut prev_dirty,
            &mut curr_dirty,
            &mut upload,
        );
        assert_eq!(gpu_current, frame1);

        // Frame 2: only skin A updates; skin B stays untouched. Both gpu_current and gpu_prev
        // must remain bit-exact with frame 2 and frame 1 respectively.
        for i in 0..4 {
            staging[i] = Mat4::from_scale(Vec3::splat((i + 10) as f32));
        }
        curr_dirty.push(0..4);
        let frame2 = staging.clone();
        step(
            &staging,
            &mut gpu_current,
            &mut gpu_prev,
            &mut prev_dirty,
            &mut curr_dirty,
            &mut upload,
        );
        assert_eq!(gpu_current, frame2);
        assert_eq!(gpu_prev, frame1);

        // Frame 3: neither skin changes (idle frame); gpu_current must still match frame2!
        let frame3 = staging.clone();
        step(
            &staging,
            &mut gpu_current,
            &mut gpu_prev,
            &mut prev_dirty,
            &mut curr_dirty,
            &mut upload,
        );
        assert_eq!(gpu_current, frame3);
        assert_eq!(gpu_prev, frame2);

        // Frame 4: skin B updates near an out-of-bounds clamp edge.
        for i in 40..44 {
            staging[i] = Mat4::from_scale(Vec3::splat((i + 50) as f32));
        }
        curr_dirty.push(40..44);
        let frame4 = staging.clone();
        step(
            &staging,
            &mut gpu_current,
            &mut gpu_prev,
            &mut prev_dirty,
            &mut curr_dirty,
            &mut upload,
        );
        assert_eq!(gpu_current, frame4);
        assert_eq!(gpu_prev, frame3);
    }
}
