use alloc::{borrow::Cow, sync::Arc};
use core::{
    ops::{DerefMut, Range},
    sync::atomic::{AtomicU8, Ordering},
};
use std::thread::{self, ThreadId};

use bevy_diagnostic::{Diagnostic, DiagnosticMeasurement, DiagnosticPath, DiagnosticsStore};
use bevy_ecs::resource::Resource;
use bevy_ecs::system::{Res, ResMut};
use bevy_platform::time::Instant;
use std::sync::Mutex;
use wgpu::{
    Buffer, BufferDescriptor, BufferSize, BufferSlice, BufferUsages, CommandEncoder, ComputePass,
    ComputePassTimestampWrites, Device, Features, MapMode, PipelineStatisticsTypes, PollType,
    QuerySet, QuerySetDescriptor, QueryType, RenderPass, RenderPassTimestampWrites,
};

use crate::renderer::{wgpu_wrapper, RenderAdapterInfo, RenderDevice, RenderQueue};

use super::RecordDiagnostics;

// buffer offset must be divisible by 256, so this constant must be divisible by 32 (=256/8)
const MAX_TIMESTAMP_QUERIES: u32 = 256;
const MAX_PIPELINE_STATISTICS: u32 = 128;

/// Maximum number of GPU-backed diagnostic frames (`QuerySet` / `MTLCounterSampleBuffer` rings)
/// allowed to be allocated simultaneously.
///
/// Bounding this prevents unbounded `QuerySet` allocation when GPU readbacks stall (for example,
/// unfocused or throttled macOS Metal windows, which otherwise hit `MTLCounterErrorDomain` and
/// trigger `DeviceLost`). When all ring slots are in flight, new frames fall back to CPU-only
/// recording until an in-flight frame retires.
pub(crate) const MAX_IN_FLIGHT_DIAGNOSTIC_FRAMES: usize = 4;

const TIMESTAMP_SIZE: u64 = 8;
const PIPELINE_STATISTICS_SIZE: u64 = 40;

const MAPPING_PENDING: u8 = 0;
const MAPPING_READY: u8 = 1;
const MAPPING_FAILED: u8 = 2;

/// Pass-boundary GPU timestamp allocation for a single render or compute pass.
///
/// Created by [`DiagnosticsRecorder::pass_timestamp_writes`] (or automatically by
/// [`crate::renderer::RenderContext::begin_tracked_render_pass`],
/// [`crate::renderer::RenderContext::begin_render_pass`], and
/// [`crate::renderer::RenderContext::begin_compute_pass`]) when the device supports
/// [`Features::TIMESTAMP_QUERY`].
#[derive(Debug, Clone)]
pub struct PassTimestampWrites {
    query_set: QuerySet,
    beginning_of_pass_write_index: u32,
    end_of_pass_write_index: u32,
}

impl PassTimestampWrites {
    /// Returns a [`RenderPassTimestampWrites`] referencing this allocation.
    pub fn render_pass(&self) -> RenderPassTimestampWrites<'_> {
        RenderPassTimestampWrites {
            query_set: &self.query_set,
            beginning_of_pass_write_index: Some(self.beginning_of_pass_write_index),
            end_of_pass_write_index: Some(self.end_of_pass_write_index),
        }
    }

    /// Returns a [`ComputePassTimestampWrites`] referencing this allocation.
    pub fn compute_pass(&self) -> ComputePassTimestampWrites<'_> {
        ComputePassTimestampWrites {
            query_set: &self.query_set,
            beginning_of_pass_write_index: Some(self.beginning_of_pass_write_index),
            end_of_pass_write_index: Some(self.end_of_pass_write_index),
        }
    }

    /// Returns the query index written at the beginning of the pass.
    pub fn beginning_of_pass_write_index(&self) -> u32 {
        self.beginning_of_pass_write_index
    }

    /// Returns the query index written at the end of the pass.
    pub fn end_of_pass_write_index(&self) -> u32 {
        self.end_of_pass_write_index
    }
}

struct DiagnosticsRecorderInternal {
    device: Device,
    timestamp_period_ns: f32,
    features: Features,
    gpu_frames_allocated: usize,
    current_frame: Mutex<FrameData>,
    submitted_frames: Vec<FrameData>,
    finished_frames: Vec<FrameData>,
    #[cfg(feature = "tracing-tracy")]
    tracy_gpu_context: Option<tracy_client::GpuContext>,
}

impl DiagnosticsRecorderInternal {
    /// Polls the device non-blockingly if any frames are awaiting GPU readback,
    /// retiring completed frames back into `finished_frames`.
    fn retire_submitted_frames(&mut self) {
        if self.submitted_frames.is_empty() {
            return;
        }

        // Non-blocking poll ensures macOS Metal and offscreen `map_async` callbacks retire
        // promptly instead of accumulating in `submitted_frames`.
        let _ = self.device.poll(PollType::Poll);

        let mut idx = 0;
        while idx < self.submitted_frames.len() {
            let timestamp = self.timestamp_period_ns;
            if self.submitted_frames[idx].run_mapped_callback(timestamp) {
                let removed = self.submitted_frames.swap_remove(idx);
                if removed.has_gpu_resources() {
                    self.finished_frames.push(removed);
                }
            } else {
                idx += 1;
            }
        }
    }
}

wgpu_wrapper!(struct WgpuDiagnosticsRecorderInternal(DiagnosticsRecorderInternal));

/// Records diagnostics into [`QuerySet`]'s keeping track of the mapping between
/// spans and indices to the corresponding entries in the [`QuerySet`].
#[derive(Resource)]
pub struct DiagnosticsRecorder(WgpuDiagnosticsRecorderInternal);

impl DiagnosticsRecorder {
    /// Creates the new `DiagnosticsRecorder`.
    pub fn new(
        adapter_info: &RenderAdapterInfo,
        device: &RenderDevice,
        queue: &RenderQueue,
    ) -> DiagnosticsRecorder {
        let features = device.features();

        #[cfg(feature = "tracing-tracy")]
        let tracy_gpu_context =
            super::tracy_gpu::new_tracy_gpu_context(adapter_info, device, queue);
        let _ = adapter_info; // Prevent unused variable warnings when tracing-tracy is not enabled

        let initial_frame = FrameData::new(
            device,
            features,
            #[cfg(feature = "tracing-tracy")]
            tracy_gpu_context.clone(),
        );
        let gpu_frames_allocated = usize::from(initial_frame.has_gpu_resources());

        DiagnosticsRecorder(WgpuDiagnosticsRecorderInternal::new(
            DiagnosticsRecorderInternal {
                device: device.wgpu_device().clone(),
                timestamp_period_ns: queue.get_timestamp_period(),
                features,
                gpu_frames_allocated,
                current_frame: Mutex::new(initial_frame),
                submitted_frames: Vec::new(),
                finished_frames: Vec::new(),
                #[cfg(feature = "tracing-tracy")]
                tracy_gpu_context,
            },
        ))
    }

    fn current_frame_mut(&mut self) -> &mut FrameData {
        self.0.current_frame.get_mut().expect("lock poisoned")
    }

    fn current_frame_lock(&self) -> impl DerefMut<Target = FrameData> + '_ {
        self.0.current_frame.lock().expect("lock poisoned")
    }

    /// Returns `true` when GPU timestamps should be recorded via pass-boundary
    /// `timestamp_writes` rather than mid-pass `write_timestamp` calls (e.g. Apple Silicon
    /// Metal and WebGPU, which support [`Features::TIMESTAMP_QUERY`] without
    /// [`Features::TIMESTAMP_QUERY_INSIDE_PASSES`]).
    #[inline]
    pub fn uses_pass_boundary_timestamps(&self) -> bool {
        self.0.features.contains(Features::TIMESTAMP_QUERY)
            && !self
                .0
                .features
                .contains(Features::TIMESTAMP_QUERY_INSIDE_PASSES)
    }

    /// Allocates beginning-of-pass and end-of-pass timestamp query indices for a render or
    /// compute pass with the given `name`.
    ///
    /// Returns `None` if [`Features::TIMESTAMP_QUERY`] is unsupported, the current frame is
    /// running in CPU-only fallback mode because the in-flight query ring is full, or
    /// `MAX_TIMESTAMP_QUERIES` has been reached for the frame.
    ///
    /// Callers that obtain a [`PassTimestampWrites`] should pass it to a render or compute pass
    /// descriptor in the current frame so the allocated query indices are written before
    /// [`DiagnosticsRecorder::resolve`] resolves the query set.
    pub fn pass_timestamp_writes(
        &self,
        name: impl Into<Cow<'static, str>>,
    ) -> Option<PassTimestampWrites> {
        self.current_frame_lock()
            .allocate_pass_timestamp_writes(name.into())
    }

    /// Allocates pass-boundary timestamps automatically for `RenderContext` pass helpers when
    /// the device relies on pass-boundary timestamps (no `TIMESTAMP_QUERY_INSIDE_PASSES`).
    pub(crate) fn auto_pass_timestamp_writes(
        &self,
        name: Cow<'static, str>,
    ) -> Option<PassTimestampWrites> {
        if !self.uses_pass_boundary_timestamps() {
            return None;
        }
        self.current_frame_lock()
            .allocate_pass_timestamp_writes(name)
    }

    /// Begins recording diagnostics for a new frame.
    pub fn begin_frame(&mut self) {
        let internal = &mut *self.0;
        internal.retire_submitted_frames();

        // If we previously fell back to a CPU-only frame because all GPU query rings were
        // in flight, reclaim a retired GPU-backed frame as soon as one becomes available.
        let current_frame = internal.current_frame.get_mut().expect("lock poisoned");
        if !current_frame.has_gpu_resources()
            && let Some(gpu_frame) = internal.finished_frames.pop()
        {
            *current_frame = gpu_frame;
        }

        current_frame.begin();
    }

    /// Copies data from [`QuerySet`]'s to a [`Buffer`], after which it can be downloaded to CPU.
    ///
    /// Should be called before [`DiagnosticsRecorder::finish_frame`].
    pub fn resolve(&mut self, encoder: &mut CommandEncoder) {
        self.current_frame_mut().resolve(encoder);
    }

    /// Finishes recording diagnostics for the current frame.
    ///
    /// The specified `callback` will be invoked when diagnostics become available.
    ///
    /// Should be called after [`DiagnosticsRecorder::resolve`],
    /// and **after** all commands buffers have been queued.
    pub fn finish_frame(
        &mut self,
        device: &RenderDevice,
        callback: impl FnOnce(RenderDiagnostics) + Send + Sync + 'static,
    ) {
        #[cfg(feature = "tracing-tracy")]
        let tracy_gpu_context = self.0.tracy_gpu_context.clone();

        let internal = &mut *self.0;
        let needs_gpu_readback = internal
            .current_frame
            .get_mut()
            .expect("lock poisoned")
            .finish(callback);

        if !needs_gpu_readback {
            // Frame completed synchronously (CPU-only fallback or no GPU queries recorded).
            // Retire any ready frames and reclaim a GPU-backed frame if we were in CPU-only mode.
            internal.retire_submitted_frames();
            let current_frame = internal.current_frame.get_mut().expect("lock poisoned");
            if !current_frame.has_gpu_resources()
                && let Some(gpu_frame) = internal.finished_frames.pop()
            {
                *current_frame = gpu_frame;
            }
            return;
        }

        // Reclaim any already-completed submitted frames before deciding whether to allocate.
        internal.retire_submitted_frames();

        // Reuse a finished GPU frame if available, allocate up to
        // MAX_IN_FLIGHT_DIAGNOSTIC_FRAMES, or fall back to a CPU-only frame with zero GPU
        // allocations so QuerySets / MTLCounterSampleBuffers stay strictly bounded.
        let new_frame = if let Some(frame) = internal.finished_frames.pop() {
            frame
        } else if internal.gpu_frames_allocated < MAX_IN_FLIGHT_DIAGNOSTIC_FRAMES {
            internal.gpu_frames_allocated += 1;
            FrameData::new(
                device,
                internal.features,
                #[cfg(feature = "tracing-tracy")]
                tracy_gpu_context,
            )
        } else {
            FrameData::new_cpu_only(device)
        };

        let old_frame = core::mem::replace(
            internal.current_frame.get_mut().expect("lock poisoned"),
            new_frame,
        );
        internal.submitted_frames.push(old_frame);
    }
}

impl RecordDiagnostics for DiagnosticsRecorder {
    fn record_f32<N>(&self, command_encoder: &mut CommandEncoder, buffer: &BufferSlice, name: N)
    where
        N: Into<Cow<'static, str>>,
    {
        assert_eq!(
            buffer.size(),
            BufferSize::new(4).unwrap().get(),
            "DiagnosticsRecorder::record_f32 buffer slice must be 4 bytes long"
        );
        assert!(
            buffer.buffer().usage().contains(BufferUsages::COPY_SRC),
            "DiagnosticsRecorder::record_f32 buffer must have BufferUsages::COPY_SRC"
        );

        self.current_frame_lock()
            .record_value(command_encoder, buffer, name.into(), true);
    }

    fn record_u32<N>(&self, command_encoder: &mut CommandEncoder, buffer: &BufferSlice, name: N)
    where
        N: Into<Cow<'static, str>>,
    {
        assert_eq!(
            buffer.size(),
            BufferSize::new(4).unwrap().get(),
            "DiagnosticsRecorder::record_u32 buffer slice must be 4 bytes long"
        );
        assert!(
            buffer.buffer().usage().contains(BufferUsages::COPY_SRC),
            "DiagnosticsRecorder::record_u32 buffer must have BufferUsages::COPY_SRC"
        );

        self.current_frame_lock()
            .record_value(command_encoder, buffer, name.into(), false);
    }

    fn begin_time_span<E: WriteTimestamp>(&self, encoder: &mut E, span_name: Cow<'static, str>) {
        self.current_frame_lock()
            .begin_time_span(encoder, span_name);
    }

    fn end_time_span<E: WriteTimestamp>(&self, encoder: &mut E) {
        self.current_frame_lock().end_time_span(encoder);
    }

    fn begin_pass_span<P: Pass>(&self, pass: &mut P, span_name: Cow<'static, str>) {
        self.current_frame_lock().begin_pass(pass, span_name);
    }

    fn end_pass_span<P: Pass>(&self, pass: &mut P) {
        self.current_frame_lock().end_pass(pass);
    }
}

struct SpanRecord {
    thread_id: ThreadId,
    path_range: Range<usize>,
    pass_kind: Option<PassKind>,
    begin_timestamp_index: Option<u32>,
    end_timestamp_index: Option<u32>,
    begin_instant: Option<Instant>,
    end_instant: Option<Instant>,
    pipeline_statistics_index: Option<u32>,
}

struct FrameData {
    device: Device,
    timestamps_query_set: Option<QuerySet>,
    num_timestamps: u32,
    supports_timestamps_inside_passes: bool,
    supports_timestamps_inside_encoders: bool,
    pipeline_statistics_query_set: Option<QuerySet>,
    num_pipeline_statistics: u32,
    buffer_size: u64,
    pipeline_statistics_buffer_offset: u64,
    resolve_buffer: Option<Buffer>,
    read_buffer: Option<Buffer>,
    path_components: Vec<Cow<'static, str>>,
    open_spans: Vec<SpanRecord>,
    closed_spans: Vec<SpanRecord>,
    value_buffers: Vec<(Buffer, Cow<'static, str>, bool)>,
    map_state: Arc<AtomicU8>,
    callback: Option<Box<dyn FnOnce(RenderDiagnostics) + Send + Sync + 'static>>,
    #[cfg(feature = "tracing-tracy")]
    tracy_gpu_context: Option<tracy_client::GpuContext>,
}

impl FrameData {
    fn new(
        device: &RenderDevice,
        features: Features,
        #[cfg(feature = "tracing-tracy")] tracy_gpu_context: Option<tracy_client::GpuContext>,
    ) -> FrameData {
        let wgpu_device = device.wgpu_device();
        let mut buffer_size = 0;

        let timestamps_query_set = if features.contains(Features::TIMESTAMP_QUERY) {
            buffer_size += u64::from(MAX_TIMESTAMP_QUERIES) * TIMESTAMP_SIZE;
            Some(wgpu_device.create_query_set(&QuerySetDescriptor {
                label: Some("timestamps_query_set"),
                ty: QueryType::Timestamp,
                count: MAX_TIMESTAMP_QUERIES,
            }))
        } else {
            None
        };

        let pipeline_statistics_buffer_offset = buffer_size;

        let pipeline_statistics_query_set =
            if features.contains(Features::PIPELINE_STATISTICS_QUERY) {
                buffer_size += u64::from(MAX_PIPELINE_STATISTICS) * PIPELINE_STATISTICS_SIZE;
                Some(wgpu_device.create_query_set(&QuerySetDescriptor {
                    label: Some("pipeline_statistics_query_set"),
                    ty: QueryType::PipelineStatistics(PipelineStatisticsTypes::all()),
                    count: MAX_PIPELINE_STATISTICS,
                }))
            } else {
                None
            };

        let (resolve_buffer, read_buffer) = if buffer_size > 0 {
            let resolve_buffer = wgpu_device.create_buffer(&BufferDescriptor {
                label: Some("render_statistics_resolve_buffer"),
                size: buffer_size,
                usage: BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let read_buffer = wgpu_device.create_buffer(&BufferDescriptor {
                label: Some("render_statistics_read_buffer"),
                size: buffer_size,
                usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            (Some(resolve_buffer), Some(read_buffer))
        } else {
            (None, None)
        };

        FrameData {
            device: wgpu_device.clone(),
            timestamps_query_set,
            num_timestamps: 0,
            supports_timestamps_inside_passes: features
                .contains(Features::TIMESTAMP_QUERY_INSIDE_PASSES),
            supports_timestamps_inside_encoders: features
                .contains(Features::TIMESTAMP_QUERY_INSIDE_ENCODERS),
            pipeline_statistics_query_set,
            num_pipeline_statistics: 0,
            buffer_size,
            pipeline_statistics_buffer_offset,
            resolve_buffer,
            read_buffer,
            path_components: Vec::new(),
            open_spans: Vec::new(),
            closed_spans: Vec::new(),
            value_buffers: Vec::new(),
            map_state: Arc::new(AtomicU8::new(MAPPING_PENDING)),
            callback: None,
            #[cfg(feature = "tracing-tracy")]
            tracy_gpu_context,
        }
    }

    /// Creates a lightweight CPU-only `FrameData` with zero GPU `QuerySet` or buffer allocations.
    ///
    /// Used when all `MAX_IN_FLIGHT_DIAGNOSTIC_FRAMES` GPU-backed frames are still in flight.
    fn new_cpu_only(device: &RenderDevice) -> FrameData {
        FrameData {
            device: device.wgpu_device().clone(),
            timestamps_query_set: None,
            num_timestamps: 0,
            supports_timestamps_inside_passes: false,
            supports_timestamps_inside_encoders: false,
            pipeline_statistics_query_set: None,
            num_pipeline_statistics: 0,
            buffer_size: 0,
            pipeline_statistics_buffer_offset: 0,
            resolve_buffer: None,
            read_buffer: None,
            path_components: Vec::new(),
            open_spans: Vec::new(),
            closed_spans: Vec::new(),
            value_buffers: Vec::new(),
            map_state: Arc::new(AtomicU8::new(MAPPING_PENDING)),
            callback: None,
            #[cfg(feature = "tracing-tracy")]
            tracy_gpu_context: None,
        }
    }

    #[inline]
    fn has_gpu_resources(&self) -> bool {
        self.read_buffer.is_some()
    }

    fn begin(&mut self) {
        self.num_timestamps = 0;
        self.num_pipeline_statistics = 0;
        self.path_components.clear();
        self.open_spans.clear();
        self.closed_spans.clear();
        self.value_buffers.clear();
    }

    fn allocate_pass_timestamp_writes(
        &mut self,
        name: Cow<'static, str>,
    ) -> Option<PassTimestampWrites> {
        if self.num_timestamps + 2 > MAX_TIMESTAMP_QUERIES {
            return None;
        }

        let query_set = self.timestamps_query_set.as_ref()?.clone();
        let begin_index = self.num_timestamps;
        let end_index = begin_index + 1;
        self.num_timestamps += 2;

        let thread_id = thread::current().id();

        // If the innermost open span on this thread has the same name and does not yet have
        // GPU timestamps (e.g. a `time_span("tonemapping")` wrapping a render pass labeled
        // `"tonemapping"` on macOS Metal), attach the pass-boundary indices directly to it
        // instead of emitting a duplicate nested `"tonemapping/tonemapping"` path.
        if let Some(parent_idx) = self
            .open_spans
            .iter()
            .rposition(|v| v.thread_id == thread_id)
        {
            let parent_span = &mut self.open_spans[parent_idx];
            if parent_span.begin_timestamp_index.is_none()
                && parent_span.end_timestamp_index.is_none()
                && self.path_components[parent_span.path_range.clone()]
                    .last()
                    .is_some_and(|last| last.as_ref() == name.as_ref())
            {
                parent_span.begin_timestamp_index = Some(begin_index);
                parent_span.end_timestamp_index = Some(end_index);
                return Some(PassTimestampWrites {
                    query_set,
                    beginning_of_pass_write_index: begin_index,
                    end_of_pass_write_index: end_index,
                });
            }
        }

        let parent_range = self
            .open_spans
            .iter()
            .rfind(|v| v.thread_id == thread_id)
            .map(|parent| parent.path_range.clone());

        let path_range = match parent_range {
            Some(parent_range) => {
                let start = self.path_components.len();
                self.path_components.extend_from_within(parent_range);
                self.path_components.push(name);
                start..self.path_components.len()
            }
            None => {
                let start = self.path_components.len();
                self.path_components.push(name);
                start..start + 1
            }
        };

        self.closed_spans.push(SpanRecord {
            thread_id,
            path_range,
            pass_kind: None,
            begin_timestamp_index: Some(begin_index),
            end_timestamp_index: Some(end_index),
            begin_instant: None,
            end_instant: None,
            pipeline_statistics_index: None,
        });

        Some(PassTimestampWrites {
            query_set,
            beginning_of_pass_write_index: begin_index,
            end_of_pass_write_index: end_index,
        })
    }

    fn write_timestamp<E: WriteTimestamp>(
        &mut self,
        encoder: &mut E,
        is_inside_pass: bool,
    ) -> Option<u32> {
        let inside_pass = is_inside_pass || E::IS_INSIDE_PASS;

        // `encoder.write_timestamp` is unsupported on WebGPU.
        if !self.supports_timestamps_inside_encoders {
            return None;
        }

        if inside_pass && !self.supports_timestamps_inside_passes {
            return None;
        }

        if self.num_timestamps >= MAX_TIMESTAMP_QUERIES {
            return None;
        }

        let set = self.timestamps_query_set.as_ref()?;
        let index = self.num_timestamps;
        if !encoder.write_timestamp(set, index) {
            return None;
        }
        self.num_timestamps += 1;
        Some(index)
    }

    fn write_pipeline_statistics(
        &mut self,
        encoder: &mut impl WritePipelineStatistics,
    ) -> Option<u32> {
        if self.num_pipeline_statistics >= MAX_PIPELINE_STATISTICS {
            return None;
        }

        let set = self.pipeline_statistics_query_set.as_ref()?;
        let index = self.num_pipeline_statistics;
        encoder.begin_pipeline_statistics_query(set, index);
        self.num_pipeline_statistics += 1;
        Some(index)
    }

    fn open_span(
        &mut self,
        pass_kind: Option<PassKind>,
        name: Cow<'static, str>,
    ) -> &mut SpanRecord {
        let thread_id = thread::current().id();

        let parent = self.open_spans.iter().rfind(|v| v.thread_id == thread_id);

        let path_range = match &parent {
            Some(parent) if parent.path_range.end == self.path_components.len() => {
                parent.path_range.start..parent.path_range.end + 1
            }
            Some(parent) => {
                self.path_components
                    .extend_from_within(parent.path_range.clone());
                self.path_components.len() - parent.path_range.len()..self.path_components.len() + 1
            }
            None => self.path_components.len()..self.path_components.len() + 1,
        };

        self.path_components.push(name);

        self.open_spans.push(SpanRecord {
            thread_id,
            path_range,
            pass_kind,
            begin_timestamp_index: None,
            end_timestamp_index: None,
            begin_instant: None,
            end_instant: None,
            pipeline_statistics_index: None,
        });

        self.open_spans.last_mut().unwrap()
    }

    fn close_span(&mut self) -> &mut SpanRecord {
        let thread_id = thread::current().id();

        let iter = self.open_spans.iter();
        let (index, _) = iter
            .enumerate()
            .rfind(|(_, v)| v.thread_id == thread_id)
            .unwrap();

        let span = self.open_spans.swap_remove(index);
        self.closed_spans.push(span);
        self.closed_spans.last_mut().unwrap()
    }

    fn record_value(
        &mut self,
        command_encoder: &mut CommandEncoder,
        buffer: &BufferSlice,
        name: Cow<'static, str>,
        is_f32: bool,
    ) {
        let dest_buffer = self.device.create_buffer(&BufferDescriptor {
            label: Some(&format!("render_diagnostic_{name}")),
            size: 4,
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        command_encoder.copy_buffer_to_buffer(
            buffer.buffer(),
            buffer.offset(),
            &dest_buffer,
            0,
            Some(buffer.size()),
        );

        command_encoder.map_buffer_on_submit(&dest_buffer, MapMode::Read, .., |_| {});

        self.value_buffers.push((dest_buffer, name, is_f32));
    }

    fn begin_time_span(&mut self, encoder: &mut impl WriteTimestamp, name: Cow<'static, str>) {
        let begin_instant = Instant::now();
        let begin_timestamp_index = self.write_timestamp(encoder, false);

        let span = self.open_span(None, name);
        span.begin_instant = Some(begin_instant);
        span.begin_timestamp_index = begin_timestamp_index;
    }

    fn end_time_span(&mut self, encoder: &mut impl WriteTimestamp) {
        let end_timestamp_index = self.write_timestamp(encoder, false);

        let span = self.close_span();
        if end_timestamp_index.is_some() {
            span.end_timestamp_index = end_timestamp_index;
        }
        span.end_instant = Some(Instant::now());
    }

    fn begin_pass<P: Pass>(&mut self, pass: &mut P, name: Cow<'static, str>) {
        let begin_instant = Instant::now();

        let begin_timestamp_index = self.write_timestamp(pass, true);
        let pipeline_statistics_index = self.write_pipeline_statistics(pass);

        let span = self.open_span(Some(P::KIND), name);
        span.begin_instant = Some(begin_instant);
        span.begin_timestamp_index = begin_timestamp_index;
        span.pipeline_statistics_index = pipeline_statistics_index;
    }

    fn end_pass(&mut self, pass: &mut impl Pass) {
        let end_timestamp_index = self.write_timestamp(pass, true);

        let span = self.close_span();
        if end_timestamp_index.is_some() {
            span.end_timestamp_index = end_timestamp_index;
        }

        if span.pipeline_statistics_index.is_some() {
            pass.end_pipeline_statistics_query();
        }

        span.end_instant = Some(Instant::now());
    }

    fn resolve(&mut self, encoder: &mut CommandEncoder) {
        let Some(resolve_buffer) = &self.resolve_buffer else {
            return;
        };

        let mut resolved_any = false;

        match &self.timestamps_query_set {
            Some(set) if self.num_timestamps > 0 => {
                encoder.resolve_query_set(set, 0..self.num_timestamps, resolve_buffer, 0);
                resolved_any = true;
            }
            _ => {}
        }

        match &self.pipeline_statistics_query_set {
            Some(set) if self.num_pipeline_statistics > 0 => {
                encoder.resolve_query_set(
                    set,
                    0..self.num_pipeline_statistics,
                    resolve_buffer,
                    self.pipeline_statistics_buffer_offset,
                );
                resolved_any = true;
            }
            _ => {}
        }

        if !resolved_any {
            return;
        }

        let Some(read_buffer) = &self.read_buffer else {
            return;
        };

        encoder.copy_buffer_to_buffer(resolve_buffer, 0, read_buffer, 0, self.buffer_size);
    }

    fn diagnostic_path(&self, range: &Range<usize>, field: &str) -> DiagnosticPath {
        DiagnosticPath::from_components(
            core::iter::once("render")
                .chain(self.path_components[range.clone()].iter().map(|v| &**v))
                .chain(core::iter::once(field)),
        )
    }

    /// Finishes the frame. Returns `true` if an async GPU readback was started and the frame
    /// must be tracked in `submitted_frames`, or `false` if the frame completed synchronously.
    fn finish(&mut self, callback: impl FnOnce(RenderDiagnostics) + Send + Sync + 'static) -> bool {
        let has_gpu_queries = self.num_timestamps > 0
            || self.num_pipeline_statistics > 0
            || !self.value_buffers.is_empty();

        let Some(read_buffer) = &self.read_buffer else {
            self.finish_cpu_only(callback);
            return false;
        };

        if !has_gpu_queries {
            self.finish_cpu_only(callback);
            return false;
        }

        self.callback = Some(Box::new(callback));
        self.map_state.store(MAPPING_PENDING, Ordering::Release);

        let map_state = self.map_state.clone();
        read_buffer.slice(..).map_async(MapMode::Read, move |res| {
            if let Err(e) = res {
                bevy_log::warn!("Failed to download render statistics buffer: {e}");
                map_state.store(MAPPING_FAILED, Ordering::Release);
                return;
            }

            map_state.store(MAPPING_READY, Ordering::Release);
        });
        true
    }

    fn finish_cpu_only(
        &mut self,
        callback: impl FnOnce(RenderDiagnostics) + Send + Sync + 'static,
    ) {
        // we still have cpu timings, so let's use them
        let mut diagnostics = Vec::new();

        for span in &self.closed_spans {
            if let (Some(begin), Some(end)) = (span.begin_instant, span.end_instant) {
                diagnostics.push(RenderDiagnostic {
                    path: self.diagnostic_path(&span.path_range, "elapsed_cpu"),
                    suffix: "ms",
                    value: (end - begin).as_secs_f64() * 1000.0,
                });
            }
        }

        for (buffer, diagnostic_path, is_f32) in self.value_buffers.drain(..) {
            let buffer = buffer.get_mapped_range(..).unwrap();
            diagnostics.push(RenderDiagnostic {
                path: DiagnosticPath::from_components(
                    core::iter::once("render").chain(core::iter::once(diagnostic_path.as_ref())),
                ),
                suffix: "",
                value: if is_f32 {
                    f32::from_le_bytes((*buffer).try_into().unwrap()) as f64
                } else {
                    u32::from_le_bytes((*buffer).try_into().unwrap()) as f64
                },
            });
        }

        callback(RenderDiagnostics(diagnostics));
    }

    // returns true if the frame is considered finished, false otherwise
    fn run_mapped_callback(&mut self, timestamp_period_ns: f32) -> bool {
        let Some(read_buffer) = &self.read_buffer else {
            return true;
        };
        match self.map_state.load(Ordering::Acquire) {
            MAPPING_PENDING => return false,
            MAPPING_FAILED => {
                self.callback = None;
                self.value_buffers.clear();
                self.map_state.store(MAPPING_PENDING, Ordering::Release);
                return true;
            }
            _ => {}
        }
        let Some(callback) = self.callback.take() else {
            read_buffer.unmap();
            self.map_state.store(MAPPING_PENDING, Ordering::Release);
            return true;
        };

        let data = read_buffer.slice(..).get_mapped_range().unwrap();

        let timestamps = data[..(self.num_timestamps * 8) as usize]
            .as_chunks()
            .0
            .iter()
            .map(|&v| u64::from_le_bytes(v))
            .collect::<Vec<u64>>();

        let start = self.pipeline_statistics_buffer_offset as usize;
        let len = (self.num_pipeline_statistics as usize) * 40;
        let pipeline_statistics = data[start..start + len]
            .as_chunks()
            .0
            .iter()
            .map(|&v| u64::from_le_bytes(v))
            .collect::<Vec<u64>>();

        let mut diagnostics = Vec::new();

        for span in &self.closed_spans {
            if let (Some(begin), Some(end)) = (span.begin_instant, span.end_instant) {
                diagnostics.push(RenderDiagnostic {
                    path: self.diagnostic_path(&span.path_range, "elapsed_cpu"),
                    suffix: "ms",
                    value: (end - begin).as_secs_f64() * 1000.0,
                });
            }

            if let (Some(begin), Some(end)) = (span.begin_timestamp_index, span.end_timestamp_index)
                && let (Some(&begin_raw), Some(&end_raw)) =
                    (timestamps.get(begin as usize), timestamps.get(end as usize))
                && begin_raw != u64::MAX
                && end_raw != u64::MAX
                && end_raw >= begin_raw
            {
                let value = (end_raw - begin_raw) as f64 * (timestamp_period_ns as f64) / 1e6;

                #[cfg(feature = "tracing-tracy")]
                {
                    // Calling span_alloc() and end_zone() here instead of in open_span() and close_span() means that tracy does not know where each GPU command was recorded on the CPU timeline.
                    // Unfortunately we must do it this way, because tracy does not play nicely with multithreaded command recording. The start/end pairs would get all mixed up.
                    // The GPU spans themselves are still accurate though, and it's probably safe to assume that each GPU span in frame N belongs to the corresponding CPU render node span from frame N-1.
                    if let Some(tracy_gpu_context) = &self.tracy_gpu_context {
                        let name = &self.path_components[span.path_range.clone()].join("/");
                        let mut tracy_gpu_span =
                            tracy_gpu_context.span_alloc(name, "", "", 0).unwrap();
                        tracy_gpu_span.end_zone();
                        tracy_gpu_span.upload_timestamp_start(begin_raw as i64);
                        tracy_gpu_span.upload_timestamp_end(end_raw as i64);
                    }
                }

                diagnostics.push(RenderDiagnostic {
                    path: self.diagnostic_path(&span.path_range, "elapsed_gpu"),
                    suffix: "ms",
                    value,
                });
            }

            if let Some(index) = span.pipeline_statistics_index {
                let index = (index as usize) * 5;

                if span.pass_kind == Some(PassKind::Render) {
                    diagnostics.push(RenderDiagnostic {
                        path: self.diagnostic_path(&span.path_range, "vertex_shader_invocations"),
                        suffix: "",
                        value: pipeline_statistics[index] as f64,
                    });

                    diagnostics.push(RenderDiagnostic {
                        path: self.diagnostic_path(&span.path_range, "clipper_invocations"),
                        suffix: "",
                        value: pipeline_statistics[index + 1] as f64,
                    });

                    diagnostics.push(RenderDiagnostic {
                        path: self.diagnostic_path(&span.path_range, "clipper_primitives_out"),
                        suffix: "",
                        value: pipeline_statistics[index + 2] as f64,
                    });

                    diagnostics.push(RenderDiagnostic {
                        path: self.diagnostic_path(&span.path_range, "fragment_shader_invocations"),
                        suffix: "",
                        value: pipeline_statistics[index + 3] as f64,
                    });
                }

                if span.pass_kind == Some(PassKind::Compute) {
                    diagnostics.push(RenderDiagnostic {
                        path: self.diagnostic_path(&span.path_range, "compute_shader_invocations"),
                        suffix: "",
                        value: pipeline_statistics[index + 4] as f64,
                    });
                }
            }
        }

        for (buffer, diagnostic_path, is_f32) in self.value_buffers.drain(..) {
            let buffer = buffer.get_mapped_range(..).unwrap();
            diagnostics.push(RenderDiagnostic {
                path: DiagnosticPath::from_components(
                    core::iter::once("render").chain(core::iter::once(diagnostic_path.as_ref())),
                ),
                suffix: "",
                value: if is_f32 {
                    f32::from_le_bytes((*buffer).try_into().unwrap()) as f64
                } else {
                    u32::from_le_bytes((*buffer).try_into().unwrap()) as f64
                },
            });
        }

        callback(RenderDiagnostics(diagnostics));

        drop(data);
        read_buffer.unmap();
        self.map_state.store(MAPPING_PENDING, Ordering::Release);

        true
    }
}

/// Resource which stores render diagnostics of the most recent frame.
#[derive(Debug, Default, Clone, Resource)]
pub struct RenderDiagnostics(Vec<RenderDiagnostic>);

/// A render diagnostic which has been recorded, but not yet stored in [`DiagnosticsStore`].
#[derive(Debug, Clone, Resource)]
pub struct RenderDiagnostic {
    pub path: DiagnosticPath,
    pub suffix: &'static str,
    pub value: f64,
}

/// Stores render diagnostics before they can be synced with the main app.
///
/// This mutex is locked twice per frame:
///  1. in `PreUpdate`, during [`sync_diagnostics`],
///  2. after rendering has finished and statistics have been downloaded from GPU.
#[derive(Debug, Default, Clone, Resource)]
pub struct RenderDiagnosticsMutex(pub(crate) Arc<Mutex<Option<RenderDiagnostics>>>);

/// Updates render diagnostics measurements.
pub fn sync_diagnostics(mutex: Res<RenderDiagnosticsMutex>, mut store: ResMut<DiagnosticsStore>) {
    let Some(diagnostics) = mutex.0.lock().ok().and_then(|mut v| v.take()) else {
        return;
    };

    let time = Instant::now();

    for diagnostic in &diagnostics.0 {
        if store.get(&diagnostic.path).is_none() {
            store.add(Diagnostic::new(diagnostic.path.clone()).with_suffix(diagnostic.suffix));
        }

        store
            .get_mut(&diagnostic.path)
            .unwrap()
            .add_measurement(DiagnosticMeasurement {
                time,
                value: diagnostic.value,
            });
    }
}

pub trait WriteTimestamp {
    const IS_INSIDE_PASS: bool;

    /// Encodes a timestamp write if supported by this encoder/platform.
    /// Returns `true` if the timestamp was written, or `false` if skipped.
    fn write_timestamp(&mut self, query_set: &QuerySet, index: u32) -> bool;
}

impl WriteTimestamp for CommandEncoder {
    const IS_INSIDE_PASS: bool = false;

    fn write_timestamp(&mut self, query_set: &QuerySet, index: u32) -> bool {
        if cfg!(target_os = "macos") {
            // When using tracy (and thus this function), rendering was flickering on macOS Tahoe.
            // See: https://github.com/bevyengine/bevy/issues/22257
            // The issue seems to be triggered when `write_timestamp` is called very close to frame
            // presentation.
            return false;
        }
        CommandEncoder::write_timestamp(self, query_set, index);
        true
    }
}

impl WriteTimestamp for RenderPass<'_> {
    const IS_INSIDE_PASS: bool = true;

    fn write_timestamp(&mut self, query_set: &QuerySet, index: u32) -> bool {
        RenderPass::write_timestamp(self, query_set, index);
        true
    }
}

impl WriteTimestamp for ComputePass<'_> {
    const IS_INSIDE_PASS: bool = true;

    fn write_timestamp(&mut self, query_set: &QuerySet, index: u32) -> bool {
        ComputePass::write_timestamp(self, query_set, index);
        true
    }
}

pub trait WritePipelineStatistics {
    fn begin_pipeline_statistics_query(&mut self, query_set: &QuerySet, index: u32);

    fn end_pipeline_statistics_query(&mut self);
}

impl WritePipelineStatistics for RenderPass<'_> {
    fn begin_pipeline_statistics_query(&mut self, query_set: &QuerySet, index: u32) {
        RenderPass::begin_pipeline_statistics_query(self, query_set, index);
    }

    fn end_pipeline_statistics_query(&mut self) {
        RenderPass::end_pipeline_statistics_query(self);
    }
}

impl WritePipelineStatistics for ComputePass<'_> {
    fn begin_pipeline_statistics_query(&mut self, query_set: &QuerySet, index: u32) {
        ComputePass::begin_pipeline_statistics_query(self, query_set, index);
    }

    fn end_pipeline_statistics_query(&mut self) {
        ComputePass::end_pipeline_statistics_query(self);
    }
}

pub trait Pass: WritePipelineStatistics + WriteTimestamp {
    const KIND: PassKind;
}

impl Pass for RenderPass<'_> {
    const KIND: PassKind = PassKind::Render;
}

impl Pass for ComputePass<'_> {
    const KIND: PassKind = PassKind::Compute;
}

#[derive(Debug, Clone, Copy, Eq, PartialEq, Hash)]
pub enum PassKind {
    Render,
    Compute,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::renderer::RenderAdapterInfo;
    use bevy_platform::future::block_on;
    use wgpu::{
        BackendOptions, Backends, CommandEncoderDescriptor, ComputePassDescriptor,
        DeviceDescriptor, Instance, InstanceDescriptor, InstanceFlags, NoopBackendOptions,
        RequestAdapterOptions,
    };

    fn create_noop_device_with_features(
        features: Features,
    ) -> (RenderAdapterInfo, RenderDevice, RenderQueue) {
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
        let adapter = block_on(instance.request_adapter(&RequestAdapterOptions::default()))
            .expect("noop backend should produce an adapter");
        let info = RenderAdapterInfo::new(adapter.get_info());
        let (device, queue) = block_on(adapter.request_device(&DeviceDescriptor {
            required_features: features,
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .expect("noop backend should produce a device");
        (info, RenderDevice::from(device), RenderQueue::new(queue))
    }

    #[test]
    fn pass_timestamp_writes_records_gpu_elapsed_without_inside_passes() {
        // Simulate Apple Silicon Metal / WebGPU: TIMESTAMP_QUERY only (no INSIDE_PASSES / INSIDE_ENCODERS).
        let (info, device, queue) = create_noop_device_with_features(Features::TIMESTAMP_QUERY);
        let mut recorder = DiagnosticsRecorder::new(&info, &device, &queue);

        assert!(recorder.uses_pass_boundary_timestamps());

        recorder.begin_frame();
        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor::default());

        // 1. Standalone pass (like main_opaque_pass_3d)
        let ts1 = recorder
            .auto_pass_timestamp_writes(Cow::Borrowed("main_opaque_pass_3d"))
            .expect("pass-boundary timestamps should be allocated");
        assert_eq!(ts1.beginning_of_pass_write_index(), 0);
        assert_eq!(ts1.end_of_pass_write_index(), 1);
        {
            let _pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("main_opaque_pass_3d"),
                timestamp_writes: Some(ts1.compute_pass()),
            });
        }

        // 2. Enclosing time_span with same name (like tonemapping): attaches to parent without nesting.
        let tonemap_span = recorder.time_span(&mut encoder, "tonemapping");
        let ts2 = recorder
            .auto_pass_timestamp_writes(Cow::Borrowed("tonemapping"))
            .expect("pass-boundary timestamps should attach to matching time_span");
        assert_eq!(ts2.beginning_of_pass_write_index(), 2);
        assert_eq!(ts2.end_of_pass_write_index(), 3);
        {
            let _pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("tonemapping"),
                timestamp_writes: Some(ts2.compute_pass()),
            });
        }
        tonemap_span.end(&mut encoder);

        // 3. Nested child passes inside a time_span (like shadow cascades inside per_view_shadow_pass).
        let shadow_span = recorder.time_span(&mut encoder, "per_view_shadow_pass");
        let ts3 = recorder
            .auto_pass_timestamp_writes(Cow::Borrowed("shadow_directional_light_0_cascade_0"))
            .expect("nested pass timestamps should be allocated");
        {
            let _pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("shadow_directional_light_0_cascade_0"),
                timestamp_writes: Some(ts3.compute_pass()),
            });
        }
        shadow_span.end(&mut encoder);

        recorder.resolve(&mut encoder);
        queue.submit([encoder.finish()]);

        let captured = Arc::new(Mutex::new(None));
        let captured_clone = captured.clone();
        recorder.finish_frame(&device, move |diagnostics| {
            *captured_clone.lock().unwrap() = Some(diagnostics);
        });

        // Next begin_frame polls non-blockingly and retires the submitted frame.
        recorder.begin_frame();

        let diagnostics = captured
            .lock()
            .unwrap()
            .take()
            .expect("diagnostics callback should have fired");
        let paths: Vec<String> = diagnostics
            .0
            .iter()
            .map(|d| d.path.as_str().to_owned())
            .collect();

        assert!(
            paths
                .iter()
                .any(|p| p == "render/main_opaque_pass_3d/elapsed_gpu"),
            "missing main_opaque_pass_3d elapsed_gpu in {paths:?}"
        );
        assert!(
            paths.iter().any(|p| p == "render/tonemapping/elapsed_gpu"),
            "missing tonemapping elapsed_gpu in {paths:?}"
        );
        assert!(
            !paths
                .iter()
                .any(|p| p == "render/tonemapping/tonemapping/elapsed_gpu"),
            "unexpected duplicate nested tonemapping path in {paths:?}"
        );
        assert!(
            paths.iter().any(|p| p
                == "render/per_view_shadow_pass/shadow_directional_light_0_cascade_0/elapsed_gpu"),
            "missing nested shadow cascade elapsed_gpu in {paths:?}"
        );
    }

    #[test]
    fn vulkan_inside_passes_does_not_auto_attach_pass_boundary_timestamps() {
        let (info, device, queue) = create_noop_device_with_features(
            Features::TIMESTAMP_QUERY
                | Features::TIMESTAMP_QUERY_INSIDE_PASSES
                | Features::TIMESTAMP_QUERY_INSIDE_ENCODERS,
        );
        let mut recorder = DiagnosticsRecorder::new(&info, &device, &queue);

        assert!(!recorder.uses_pass_boundary_timestamps());

        recorder.begin_frame();
        assert!(
            recorder
                .auto_pass_timestamp_writes(Cow::Borrowed("main_opaque_pass_3d"))
                .is_none(),
            "auto pass-boundary timestamps must not double-record when TIMESTAMP_QUERY_INSIDE_PASSES is present"
        );
        assert!(
            recorder.pass_timestamp_writes("explicit_pass").is_some(),
            "explicit pass_timestamp_writes should still work whenever TIMESTAMP_QUERY is present"
        );
    }

    #[test]
    fn bounded_query_set_ring_caps_in_flight_frames_and_recovers() {
        let (info, device, queue) = create_noop_device_with_features(Features::TIMESTAMP_QUERY);
        let mut recorder = DiagnosticsRecorder::new(&info, &device, &queue);

        // Simulate a GPU stall by forcing every submitted frame to stay MAPPING_PENDING.
        // We run many frames in a row and verify QuerySet allocation never exceeds the cap.
        let mut cpu_only_callbacks = 0usize;
        for frame_idx in 0..20 {
            recorder.begin_frame();
            let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor::default());
            let span = recorder.time_span(&mut encoder, "cpu_span");
            let ts = recorder.pass_timestamp_writes("pass");
            if let Some(ts) = ts {
                let _pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                    label: Some("pass"),
                    timestamp_writes: Some(ts.compute_pass()),
                });
            }
            span.end(&mut encoder);
            recorder.resolve(&mut encoder);
            queue.submit([encoder.finish()]);

            let fired = Arc::new(core::sync::atomic::AtomicBool::new(false));
            let fired_clone = fired.clone();
            recorder.finish_frame(&device, move |diagnostics| {
                if diagnostics
                    .0
                    .iter()
                    .any(|d| d.path.as_str() == "render/cpu_span/elapsed_cpu")
                {
                    fired_clone.store(true, Ordering::Release);
                }
            });

            // Consume noop's one-shot map_async completion once, then pin map_state to
            // MAPPING_PENDING so subsequent non-blocking polls simulate a genuinely stalled GPU
            // (while keeping the underlying read_buffer validly mapped for recovery testing).
            if frame_idx < MAX_IN_FLIGHT_DIAGNOSTIC_FRAMES {
                let _ = device.poll(PollType::Poll);
                for submitted in &recorder.0.submitted_frames {
                    submitted
                        .map_state
                        .store(MAPPING_PENDING, Ordering::Release);
                }
            }

            if frame_idx >= MAX_IN_FLIGHT_DIAGNOSTIC_FRAMES {
                assert!(
                    fired.load(Ordering::Acquire),
                    "CPU-only fallback frames must still report CPU timings synchronously"
                );
                cpu_only_callbacks += 1;
            }

            assert!(
                recorder.0.gpu_frames_allocated <= MAX_IN_FLIGHT_DIAGNOSTIC_FRAMES,
                "allocated GPU frames {} exceeded cap {}",
                recorder.0.gpu_frames_allocated,
                MAX_IN_FLIGHT_DIAGNOSTIC_FRAMES
            );
            assert!(
                recorder.0.submitted_frames.len() <= MAX_IN_FLIGHT_DIAGNOSTIC_FRAMES,
                "submitted frames {} exceeded cap {}",
                recorder.0.submitted_frames.len(),
                MAX_IN_FLIGHT_DIAGNOSTIC_FRAMES
            );
        }

        assert_eq!(
            recorder.0.gpu_frames_allocated,
            MAX_IN_FLIGHT_DIAGNOSTIC_FRAMES
        );
        assert_eq!(
            recorder.0.submitted_frames.len(),
            MAX_IN_FLIGHT_DIAGNOSTIC_FRAMES
        );
        assert!(cpu_only_callbacks > 0);
        assert!(
            !recorder.current_frame_mut().has_gpu_resources(),
            "recorder should be in CPU-only fallback mode while ring is saturated"
        );

        // Now allow all in-flight frames to complete and verify GPU recording resumes seamlessly.
        for submitted in &recorder.0.submitted_frames {
            submitted.map_state.store(MAPPING_READY, Ordering::Release);
        }
        recorder.begin_frame();
        assert!(recorder.0.submitted_frames.is_empty());
        assert!(
            recorder.current_frame_mut().has_gpu_resources(),
            "recorder must reclaim a GPU-backed frame once in-flight frames retire"
        );
        assert!(recorder.pass_timestamp_writes("recovered_pass").is_some());
    }

    #[test]
    fn failed_map_async_reclaims_frame_without_leaking() {
        let (info, device, queue) = create_noop_device_with_features(Features::TIMESTAMP_QUERY);
        let mut recorder = DiagnosticsRecorder::new(&info, &device, &queue);

        recorder.begin_frame();
        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor::default());
        let ts = recorder.pass_timestamp_writes("pass").unwrap();
        {
            let _pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("pass"),
                timestamp_writes: Some(ts.compute_pass()),
            });
        }
        recorder.resolve(&mut encoder);
        queue.submit([encoder.finish()]);
        recorder.finish_frame(&device, |_| {});

        assert_eq!(recorder.0.submitted_frames.len(), 1);
        recorder.0.submitted_frames[0]
            .map_state
            .store(MAPPING_FAILED, Ordering::Release);

        recorder.begin_frame();
        assert!(recorder.0.submitted_frames.is_empty());
        assert_eq!(recorder.0.finished_frames.len(), 1);
    }

    #[test]
    fn begin_frame_nonblocking_poll_reuses_query_sets_in_steady_state() {
        let (info, device, queue) = create_noop_device_with_features(Features::TIMESTAMP_QUERY);
        let mut recorder = DiagnosticsRecorder::new(&info, &device, &queue);

        for _ in 0..16 {
            recorder.begin_frame();
            let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor::default());
            let ts = recorder.pass_timestamp_writes("pass").unwrap();
            {
                let _pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                    label: Some("pass"),
                    timestamp_writes: Some(ts.compute_pass()),
                });
            }
            recorder.resolve(&mut encoder);
            queue.submit([encoder.finish()]);
            recorder.finish_frame(&device, |_| {});
        }

        // Non-blocking polling in begin_frame / finish_frame should recycle QuerySets without
        // ever growing past 2 ring slots in steady state.
        assert!(
            recorder.0.gpu_frames_allocated <= 2,
            "expected steady-state QuerySet reuse (<= 2), got {}",
            recorder.0.gpu_frames_allocated
        );
    }
}
