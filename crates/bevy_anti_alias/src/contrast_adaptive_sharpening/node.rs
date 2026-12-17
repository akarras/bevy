use crate::contrast_adaptive_sharpening::ViewCasPipeline;
use bevy_ecs::{entity::EntityHashMap, prelude::*};
use bevy_render::{
    diagnostic::RecordDiagnostics,
    extract_component::{ComponentUniforms, DynamicUniformIndex},
    render_resource::{
        BindGroup, BindGroupEntries, BufferId, Operations, PipelineCache,
        RenderPassColorAttachment, RenderPassDescriptor, TextureViewId,
    },
    renderer::{RenderContext, ViewQuery},
    view::{ExtractedView, ViewTarget},
};

use super::{CasPipeline, CasUniform};

pub fn cas(
    view: ViewQuery<
        (
            Entity,
            &ViewTarget,
            &ViewCasPipeline,
            &DynamicUniformIndex<CasUniform>,
        ),
        With<ExtractedView>,
    >,
    pass_views: Query<(), (With<ViewCasPipeline>, With<ExtractedView>)>,
    sharpening_pipeline: Res<CasPipeline>,
    pipeline_cache: Res<PipelineCache>,
    uniforms: Res<ComponentUniforms<CasUniform>>,
    mut ctx: RenderContext,
    mut cached_bind_groups: Local<EntityHashMap<(BufferId, TextureViewId, BindGroup)>>,
) {
    let (view_entity, target, pipeline, uniform_index) = view.into_inner();

    // Drop the bind groups of views that no longer run the pass, so their main
    // textures can be freed.
    cached_bind_groups.retain(|entity, _| pass_views.contains(*entity));

    let Some(uniforms_buffer) = uniforms.buffer() else {
        return;
    };
    let uniforms_id = uniforms_buffer.id();
    let Some(uniforms_binding) = uniforms.binding() else {
        return;
    };

    let Some(pipeline) = pipeline_cache.get_render_pipeline(pipeline.0) else {
        return;
    };

    let view_target = target.post_process_write();
    let source = view_target.source;
    let destination = view_target.destination;

    let valid = cached_bind_groups
        .get(&view_entity)
        .is_some_and(|(buffer_id, texture_id, _)| {
            source.id() == *texture_id && uniforms_id == *buffer_id
        });
    if !valid {
        let bind_group = ctx.render_device().create_bind_group(
            "cas_bind_group",
            &pipeline_cache.get_bind_group_layout(&sharpening_pipeline.layout),
            &BindGroupEntries::sequential((
                view_target.source,
                &sharpening_pipeline.sampler,
                uniforms_binding,
            )),
        );

        cached_bind_groups.insert(view_entity, (uniforms_id, source.id(), bind_group));
    }
    let bind_group = &cached_bind_groups[&view_entity].2;

    let pass_descriptor = RenderPassDescriptor {
        label: Some("contrast_adaptive_sharpening"),
        color_attachments: &[Some(RenderPassColorAttachment {
            view: destination,
            depth_slice: None,
            resolve_target: None,
            ops: Operations::default(),
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    };

    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let time_span = diagnostics.time_span(ctx.command_encoder(), "contrast_adaptive_sharpening");

    {
        let mut render_pass = ctx.command_encoder().begin_render_pass(&pass_descriptor);
        let pass_span = diagnostics.pass_span(&mut render_pass, "contrast_adaptive_sharpening");

        render_pass.set_pipeline(pipeline);
        render_pass.set_bind_group(0, bind_group, &[uniform_index.index()]);
        render_pass.draw(0..3, 0..1);

        pass_span.end(&mut render_pass);
    }

    time_span.end(ctx.command_encoder());
}
