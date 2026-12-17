use crate::fxaa::{CameraFxaaPipeline, Fxaa, FxaaPipeline};
use bevy_ecs::{entity::EntityHashMap, prelude::*};
use bevy_render::{
    diagnostic::RecordDiagnostics,
    render_resource::{
        BindGroup, BindGroupEntries, Operations, PipelineCache, RenderPassColorAttachment,
        RenderPassDescriptor, TextureViewId,
    },
    renderer::{RenderContext, ViewQuery},
    view::ViewTarget,
};

pub fn fxaa(
    view: ViewQuery<(Entity, &ViewTarget, &CameraFxaaPipeline, &Fxaa)>,
    pass_views: Query<(), With<CameraFxaaPipeline>>,
    fxaa_pipeline: Res<FxaaPipeline>,
    pipeline_cache: Res<PipelineCache>,
    mut ctx: RenderContext,
    mut cached_bind_groups: Local<EntityHashMap<(TextureViewId, BindGroup)>>,
) {
    let (view_entity, target, pipeline, fxaa) = view.into_inner();

    // Drop the bind groups of views that no longer run the pass, so their main
    // textures can be freed.
    cached_bind_groups.retain(|entity, _| pass_views.contains(*entity));

    if !fxaa.enabled {
        return;
    }

    let Some(pipeline) = pipeline_cache.get_render_pipeline(pipeline.pipeline_id) else {
        return;
    };

    let post_process = target.post_process_write();
    let source = post_process.source;
    let destination = post_process.destination;

    let valid = cached_bind_groups
        .get(&view_entity)
        .is_some_and(|(id, _)| source.id() == *id);
    if !valid {
        let bind_group = ctx.render_device().create_bind_group(
            None,
            &pipeline_cache.get_bind_group_layout(&fxaa_pipeline.texture_bind_group),
            &BindGroupEntries::sequential((source, &fxaa_pipeline.sampler)),
        );

        cached_bind_groups.insert(view_entity, (source.id(), bind_group));
    }
    let bind_group = &cached_bind_groups[&view_entity].1;

    let pass_descriptor = RenderPassDescriptor {
        label: Some("fxaa"),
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
    let time_span = diagnostics.time_span(ctx.command_encoder(), "fxaa");

    {
        let mut render_pass = ctx.command_encoder().begin_render_pass(&pass_descriptor);
        let pass_span = diagnostics.pass_span(&mut render_pass, "fxaa");

        render_pass.set_pipeline(pipeline);
        render_pass.set_bind_group(0, bind_group, &[]);
        render_pass.draw(0..3, 0..1);

        pass_span.end(&mut render_pass);
    }

    time_span.end(ctx.command_encoder());
}
