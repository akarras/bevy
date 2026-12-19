//! Pooled upload staging ring for [`super::RenderQueue::write_buffer`].
//!
//! `wgpu::Queue::write_buffer` allocates, maps, unmaps, and destroys a fresh backend staging
//! resource on every call. On DX12 in particular, each call runs `GetResourceAllocationInfo`
//! (minimum 64 KiB placed buffer), takes the global `gpu-allocator` lock across
//! `CreatePlacedResource`, calls `SetName`/`Map`/`Unmap`, and frees the resource during
//! `Queue::submit` maintenance. Scenes that issue hundreds of small per-frame `write_buffer`
//! uploads can lose 8–10 ms/frame on the render thread to that churn alone.
//!
//! [`BufferStagingPool`] coalesces `RenderQueue::write_buffer` calls into a reusable CPU staging
//! buffer and flushes them in a single `CommandEncoder` using pooled `MAP_WRITE | COPY_SRC`
//! chunks right before `Queue::submit`. Chunks are recycled asynchronously via `map_async(Write)`
//! and reclaimed automatically when `wgpu` polls completed submissions on subsequent submits.

use alloc::{sync::Arc, vec::Vec};
use bevy_platform::sync::{Mutex, PoisonError};
use core::sync::atomic::{AtomicBool, Ordering};
use wgpu::{
    Buffer, BufferAddress, BufferDescriptor, BufferUsages, CommandBuffer, CommandEncoderDescriptor,
    Device, MapMode, Queue, COPY_BUFFER_ALIGNMENT, MAP_ALIGNMENT,
};

/// Minimum size of a pooled upload chunk (2 MiB).
const MIN_CHUNK_SIZE: BufferAddress = 2 * 1024 * 1024;
/// Maximum single write or pooled batch size kept in the chunk pool (16 MiB).
/// Larger one-shot uploads bypass the pool so asset loading spikes do not keep
/// oversized staging buffers resident.
const MAX_POOLED_CHUNK_SIZE: BufferAddress = 16 * 1024 * 1024;
/// Maximum number of idle mapped chunks retained in the free list.
const MAX_FREE_CHUNKS: usize = 6;
/// Number of flushes an idle free chunk may sit unused before being evicted.
const MAX_IDLE_FLUSHES: u64 = 180;
/// Alignment for sub-allocations inside a chunk: satisfies both `COPY_BUFFER_ALIGNMENT` (4)
/// and `MAP_ALIGNMENT` (8), while keeping memcpy slices 16-byte aligned.
const WRITE_ALIGNMENT: usize = 16;

const _: () = {
    assert!(WRITE_ALIGNMENT >= COPY_BUFFER_ALIGNMENT as usize);
    assert!(WRITE_ALIGNMENT >= MAP_ALIGNMENT as usize);
    assert!(WRITE_ALIGNMENT.is_power_of_two());
};

#[inline]
const fn align_up(value: usize, alignment: usize) -> usize {
    (value + alignment - 1) & !(alignment - 1)
}

struct PendingCopy {
    dst: Buffer,
    dst_offset: BufferAddress,
    src_offset: BufferAddress,
    size: BufferAddress,
}

struct FreeChunk {
    buffer: Buffer,
    last_used_flush: u64,
}

#[derive(Default)]
struct StagingState {
    staging_bytes: Vec<u8>,
    pending_copies: Vec<PendingCopy>,
    free_chunks: Vec<FreeChunk>,
    scratch_vecs: Vec<Vec<u8>>,
    flush_generation: u64,
}

impl StagingState {
    fn drain_returned(&mut self, returned: &Mutex<Vec<Buffer>>) {
        let mut guard = returned.lock().unwrap_or_else(PoisonError::into_inner);
        let generation = self.flush_generation;
        for buffer in guard.drain(..) {
            self.free_chunks.push(FreeChunk {
                buffer,
                last_used_flush: generation,
            });
        }
    }

    fn take_chunk(&mut self, device: &Device, required_size: BufferAddress) -> Buffer {
        // Choose the smallest free chunk that fits `required_size` to maximize reuse
        // without wasting oversized chunks on small batches.
        let mut best_index: Option<usize> = None;
        let mut best_size = BufferAddress::MAX;
        for (i, chunk) in self.free_chunks.iter().enumerate() {
            let size = chunk.buffer.size();
            if size >= required_size && size < best_size {
                best_index = Some(i);
                best_size = size;
            }
        }

        if let Some(index) = best_index {
            self.free_chunks.swap_remove(index).buffer
        } else {
            let alloc_size = required_size
                .checked_next_power_of_two()
                .unwrap_or(required_size)
                .max(MIN_CHUNK_SIZE);
            device.create_buffer(&BufferDescriptor {
                label: Some("bevy_render_staging_chunk"),
                size: alloc_size,
                usage: BufferUsages::MAP_WRITE | BufferUsages::COPY_SRC,
                mapped_at_creation: true,
            })
        }
    }

    fn evict_stale_chunks(&mut self) {
        let current = self.flush_generation;
        self.free_chunks
            .retain(|chunk| current.saturating_sub(chunk.last_used_flush) <= MAX_IDLE_FLUSHES);

        while self.free_chunks.len() > MAX_FREE_CHUNKS {
            // Drop the oldest-used chunk first.
            if let Some((oldest_idx, _)) = self
                .free_chunks
                .iter()
                .enumerate()
                .min_by_key(|(_, c)| (c.last_used_flush, c.buffer.size()))
            {
                self.free_chunks.swap_remove(oldest_idx);
            } else {
                break;
            }
        }
    }
}

pub(crate) struct BufferStagingPool {
    device: Device,
    state: Mutex<StagingState>,
    returned_chunks: Arc<Mutex<Vec<Buffer>>>,
    /// Serializes flush + queue submit so concurrent submits preserve FIFO write ordering,
    /// while remaining completely independent of `returned_chunks` (locked inside `map_async`
    /// callbacks fired during `Queue::submit`).
    submit_gate: Mutex<()>,
    has_pending: AtomicBool,
}

// Short-circuit `Send + Sync` (matching `wgpu_wrapper!`) so downstream crates using
// `Res<RenderQueue>` do not hit the trait-solver recursion limit walking `wgpu::Buffer`.
const _: () = {
    const fn assert_sync_send<T: Sync + Send>() {}
    assert_sync_send::<Device>();
    assert_sync_send::<Mutex<StagingState>>();
    assert_sync_send::<Arc<Mutex<Vec<Buffer>>>>();
    assert_sync_send::<Mutex<()>>();
    assert_sync_send::<AtomicBool>();
};
#[expect(
    unsafe_code,
    reason = "Short-circuit auto-trait Send for trait-solver depth."
)]
// SAFETY: Every field of `BufferStagingPool` is verified `Send + Sync` above.
unsafe impl Send for BufferStagingPool {}
#[expect(
    unsafe_code,
    reason = "Short-circuit auto-trait Sync for trait-solver depth."
)]
// SAFETY: Every field of `BufferStagingPool` is verified `Send + Sync` above.
unsafe impl Sync for BufferStagingPool {}

impl BufferStagingPool {
    pub(crate) fn new(device: Device) -> Self {
        Self {
            device,
            state: Mutex::new(StagingState::default()),
            returned_chunks: Arc::new(Mutex::new(Vec::new())),
            submit_gate: Mutex::new(()),
            has_pending: AtomicBool::new(false),
        }
    }

    #[inline]
    pub(crate) fn has_pending(&self) -> bool {
        self.has_pending.load(Ordering::Acquire)
    }

    /// Returns `true` if a staged write targeting `buffer` is currently queued.
    pub(crate) fn has_pending_for(&self, buffer: &Buffer) -> bool {
        if !self.has_pending() {
            return false;
        }
        let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.pending_copies.iter().any(|c| c.dst == *buffer)
    }

    /// Stages a buffer write for coalesced upload on the next queue submission.
    ///
    /// Falls back directly to `queue.write_buffer` (flushing any prior staged writes first
    /// when needed to preserve FIFO ordering) for empty, invalid/misaligned, or oversized
    /// writes.
    pub(crate) fn write_buffer(
        &self,
        queue: &Queue,
        buffer: &Buffer,
        offset: BufferAddress,
        data: &[u8],
    ) {
        let len = data.len() as BufferAddress;
        let can_stage = len > 0
            && len <= MAX_POOLED_CHUNK_SIZE
            && offset.is_multiple_of(COPY_BUFFER_ALIGNMENT)
            && len.is_multiple_of(COPY_BUFFER_ALIGNMENT)
            && offset
                .checked_add(len)
                .is_some_and(|end| end <= buffer.size())
            && buffer.usage().contains(BufferUsages::COPY_DST);

        if !can_stage {
            if len > 0 && self.has_pending_for(buffer) {
                self.flush_only(queue);
            }
            queue.write_buffer(buffer, offset, data);
            return;
        }

        let aligned_len = align_up(data.len(), WRITE_ALIGNMENT);

        loop {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            let src_offset = align_up(state.staging_bytes.len(), WRITE_ALIGNMENT);
            let next_end = src_offset + aligned_len;

            if next_end as BufferAddress > MAX_POOLED_CHUNK_SIZE && !state.pending_copies.is_empty()
            {
                drop(state);
                self.flush_only(queue);
                continue;
            }

            if src_offset > state.staging_bytes.len() {
                state.staging_bytes.resize(src_offset, 0);
            }
            state.staging_bytes.extend_from_slice(data);
            if next_end > state.staging_bytes.len() {
                state.staging_bytes.resize(next_end, 0);
            }

            state.pending_copies.push(PendingCopy {
                dst: buffer.clone(),
                dst_offset: offset,
                src_offset: src_offset as BufferAddress,
                size: len,
            });
            self.has_pending.store(true, Ordering::Release);
            return;
        }
    }

    /// Checks out a cleared, reusable CPU scratch buffer for staged dynamic uniform writers.
    pub(crate) fn take_scratch_vec(&self, min_capacity: usize) -> Vec<u8> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(mut v) = state.scratch_vecs.pop() {
            v.clear();
            if v.capacity() < min_capacity {
                v.reserve(min_capacity - v.capacity());
            }
            v
        } else {
            Vec::with_capacity(min_capacity)
        }
    }

    /// Commits bytes written to a checked-out scratch buffer into the staging pool and recycles
    /// the scratch allocation.
    pub(crate) fn finish_scratch_write(
        &self,
        queue: &Queue,
        buffer: &Buffer,
        offset: BufferAddress,
        mut data: Vec<u8>,
    ) {
        if !data.is_empty() {
            let align = COPY_BUFFER_ALIGNMENT as usize;
            let rem = data.len() % align;
            if rem != 0 {
                let padded = data.len() + (align - rem);
                if (offset as usize).saturating_add(padded) <= buffer.size() as usize {
                    data.resize(padded, 0);
                }
            }
            self.write_buffer(queue, buffer, offset, &data);
        }
        data.clear();
        if data.capacity() <= 1024 * 1024 {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            if state.scratch_vecs.len() < 16 {
                state.scratch_vecs.push(data);
            }
        }
    }

    /// Flushes any staged buffer writes as a standalone submission.
    pub(crate) fn flush_only(&self, queue: &Queue) {
        if !self.has_pending() {
            return;
        }
        let _ = self.submit(queue, core::iter::empty());
    }

    /// Encodes any staged buffer writes into a single upload command buffer, prepends it to
    /// `command_buffers`, submits to `queue`, and schedules async remapping of the staging chunk.
    pub(crate) fn submit<I: IntoIterator<Item = CommandBuffer>>(
        &self,
        queue: &Queue,
        command_buffers: I,
    ) -> wgpu::SubmissionIndex {
        let _submit_guard = self
            .submit_gate
            .lock()
            .unwrap_or_else(PoisonError::into_inner);

        let prepared = self.prepare_upload_command_buffer();
        match prepared {
            Some((upload_cmd, chunk)) => {
                let index = queue.submit(core::iter::once(upload_cmd).chain(command_buffers));
                self.recycle_chunk(chunk);
                index
            }
            None => queue.submit(command_buffers),
        }
    }

    fn prepare_upload_command_buffer(&self) -> Option<(CommandBuffer, Buffer)> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.drain_returned(&self.returned_chunks);

        if state.pending_copies.is_empty() {
            state.staging_bytes.clear();
            self.has_pending.store(false, Ordering::Release);
            state.evict_stale_chunks();
            return None;
        }

        state.flush_generation = state.flush_generation.wrapping_add(1);
        let total_bytes = state.staging_bytes.len() as BufferAddress;
        debug_assert!(total_bytes > 0 && total_bytes.is_multiple_of(MAP_ALIGNMENT));

        let chunk = state.take_chunk(&self.device, total_bytes);
        {
            let mut mapped = chunk
                .slice(0..total_bytes)
                .get_mapped_range_mut()
                .expect("pooled staging chunk must be mapped for write");
            mapped.copy_from_slice(&state.staging_bytes);
        }
        chunk.unmap();

        let mut encoder = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("bevy_render_staging_upload"),
            });
        for copy in state.pending_copies.drain(..) {
            encoder.copy_buffer_to_buffer(
                &chunk,
                copy.src_offset,
                &copy.dst,
                copy.dst_offset,
                copy.size,
            );
        }
        state.staging_bytes.clear();
        self.has_pending.store(false, Ordering::Release);
        state.evict_stale_chunks();

        Some((encoder.finish(), chunk))
    }

    fn recycle_chunk(&self, chunk: Buffer) {
        if chunk.size() > MAX_POOLED_CHUNK_SIZE {
            return;
        }
        let returned = Arc::clone(&self.returned_chunks);
        let chunk_for_cb = chunk.clone();
        chunk.slice(..).map_async(MapMode::Write, move |result| {
            if result.is_ok() {
                let mut guard = returned.lock().unwrap_or_else(PoisonError::into_inner);
                if guard.len() < MAX_FREE_CHUNKS {
                    guard.push(chunk_for_cb);
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::renderer::RenderQueue;
    use wgpu::{
        BackendOptions, Backends, DeviceDescriptor, Features, Instance, InstanceDescriptor,
        InstanceFlags, Limits, NoopBackendOptions, RequestAdapterOptions,
    };

    fn create_noop_device_and_queue() -> (Device, RenderQueue) {
        let instance = Instance::new(InstanceDescriptor {
            backends: Backends::NOOP,
            flags: InstanceFlags::default(),
            memory_budget_thresholds: Default::default(),
            display: None,
            backend_options: BackendOptions {
                noop: NoopBackendOptions {
                    enable: true,
                    ..Default::default()
                },
                ..Default::default()
            },
        });
        let adapter =
            bevy_tasks::block_on(instance.request_adapter(&RequestAdapterOptions::default()))
                .expect("noop adapter");
        let (device, queue) = bevy_tasks::block_on(adapter.request_device(&DeviceDescriptor {
            required_features: Features::empty(),
            required_limits: Limits::default(),
            ..Default::default()
        }))
        .expect("noop device");
        let render_queue = RenderQueue::with_device(queue, device.clone());
        (device, render_queue)
    }

    #[test]
    fn coalesces_multiple_writes_and_recycles_chunks() {
        let (device, queue) = create_noop_device_and_queue();
        let dst_a = device.create_buffer(&BufferDescriptor {
            label: Some("dst_a"),
            size: 1024,
            usage: BufferUsages::COPY_DST | BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let dst_b = device.create_buffer(&BufferDescriptor {
            label: Some("dst_b"),
            size: 1024,
            usage: BufferUsages::COPY_DST | BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let payload_a = [0x11u8; 64];
        let payload_b = [0x22u8; 20]; // 20 bytes -> not 8-byte aligned, tests 16-byte padding

        for _ in 0..8 {
            queue.write_buffer(&dst_a, 0, &payload_a);
            queue.write_buffer(&dst_b, 16, &payload_b);
            assert!(queue.has_staged_writes());
            queue.submit([]);
            assert!(!queue.has_staged_writes());
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
        }

        // After polling, the recycled chunk should be returned and reused without unbounded growth.
        let pool = queue.staging_pool.as_ref().expect("staging pool enabled");
        let mut state = pool.state.lock().unwrap();
        state.drain_returned(&pool.returned_chunks);
        assert_eq!(state.free_chunks.len(), 1);
        assert_eq!(state.free_chunks[0].buffer.size(), MIN_CHUNK_SIZE);
    }

    #[test]
    fn flush_staged_writes_clears_pending_for_target() {
        let (device, queue) = create_noop_device_and_queue();
        let dst = device.create_buffer(&BufferDescriptor {
            label: Some("dst"),
            size: 256,
            usage: BufferUsages::COPY_DST | BufferUsages::UNIFORM,
            mapped_at_creation: false,
        });

        queue.write_buffer(&dst, 0, &[1u8; 16]);
        let pool = queue.staging_pool.as_ref().unwrap();
        assert!(pool.has_pending_for(&dst));

        queue.flush_staged_writes();
        assert!(!pool.has_pending_for(&dst));
    }

    #[test]
    fn dynamic_uniform_writer_stages_and_recycles_scratch() {
        use crate::{render_resource::DynamicUniformBuffer, renderer::RenderDevice};
        use bevy_math::Vec4;

        let (device, queue) = create_noop_device_and_queue();
        let render_device = RenderDevice::from(device);
        let mut uniforms = DynamicUniformBuffer::<Vec4>::default();

        for _ in 0..4 {
            {
                let mut writer = uniforms
                    .get_writer(2, &render_device, &queue)
                    .expect("writer");
                let o0 = writer.write(&Vec4::new(1.0, 2.0, 3.0, 4.0));
                let o1 = writer.write(&Vec4::new(5.0, 6.0, 7.0, 8.0));
                assert_eq!(o0, 0);
                assert!(o1 >= 256);
            }
            assert!(queue.has_staged_writes());
            queue.submit([]);
            assert!(!queue.has_staged_writes());
        }

        let pool = queue.staging_pool.as_ref().unwrap();
        let state = pool.state.lock().unwrap();
        assert_eq!(state.scratch_vecs.len(), 1);
    }
}
