use crate::{
    core_3d::{Core3dMsaaColorUsage, Opaque3d, Transparent3d},
    oit::OrderIndependentTransparencySettings,
    skybox::{SkyboxBindGroup, SkyboxPipelineId},
};
use bevy_camera::{MainPassResolutionOverride, Viewport};
use bevy_ecs::prelude::*;
use bevy_log::error;
#[cfg(feature = "trace")]
use bevy_log::info_span;
use bevy_render::{
    camera::ExtractedCamera,
    diagnostic::RecordDiagnostics,
    render_phase::{ViewBinnedRenderPhases, ViewSortedRenderPhases},
    render_resource::{PipelineCache, RenderPassDescriptor, StoreOp},
    renderer::{RenderContext, ViewQuery},
    view::{
        ExtractedView, RetainedViewEntity, ViewDepthStencilTexture, ViewTarget, ViewUniformOffset,
    },
};

use super::AlphaMask3d;

/// Computes `(resolve, store)` for [`main_opaque_pass_3d`]'s MSAA color attachment.
#[inline]
pub(crate) fn main_opaque_msaa_color_ops(
    view_key: RetainedViewEntity,
    has_transparent_items: bool,
    has_oit: bool,
    msaa_usage: Option<&Core3dMsaaColorUsage>,
) -> (bool, StoreOp) {
    let transparent_will_run = !has_oit && has_transparent_items;
    let has_post_opaque_msaa = has_oit
        || transparent_will_run
        || msaa_usage.is_none_or(|usage| usage.msaa_pass_after_opaque.contains(&view_key));
    let resolve = !transparent_will_run
        || msaa_usage.is_none_or(|usage| usage.needs_opaque_resolve.contains(&view_key));
    let store = if has_post_opaque_msaa {
        StoreOp::Store
    } else {
        StoreOp::Discard
    };
    (resolve, store)
}

pub fn main_opaque_pass_3d(
    world: &World,
    view: ViewQuery<(
        &ExtractedCamera,
        &ExtractedView,
        &ViewTarget,
        &ViewDepthStencilTexture,
        Option<&SkyboxPipelineId>,
        Option<&SkyboxBindGroup>,
        &ViewUniformOffset,
        Option<&MainPassResolutionOverride>,
        Has<OrderIndependentTransparencySettings>,
    )>,
    opaque_phases: Res<ViewBinnedRenderPhases<Opaque3d>>,
    alpha_mask_phases: Res<ViewBinnedRenderPhases<AlphaMask3d>>,
    transparent_phases: Res<ViewSortedRenderPhases<Transparent3d>>,
    msaa_usage: Option<Res<Core3dMsaaColorUsage>>,
    pipeline_cache: Res<PipelineCache>,
    mut ctx: RenderContext,
) {
    let view_entity = view.entity();

    let (
        camera,
        extracted_view,
        target,
        depth,
        skybox_pipeline,
        skybox_bind_group,
        view_uniform_offset,
        resolution_override,
        has_oit,
    ) = view.into_inner();

    let (Some(opaque_phase), Some(alpha_mask_phase)) = (
        opaque_phases.get(&extracted_view.retained_view_entity),
        alpha_mask_phases.get(&extracted_view.retained_view_entity),
    ) else {
        return;
    };

    #[cfg(feature = "trace")]
    let _main_opaque_pass_3d_span = info_span!("main_opaque_pass_3d").entered();

    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();

    let has_transparent_items = transparent_phases
        .get(&extracted_view.retained_view_entity)
        .is_some_and(|phase| !phase.items.is_empty());
    let (resolve, store) = main_opaque_msaa_color_ops(
        extracted_view.retained_view_entity,
        has_transparent_items,
        has_oit,
        msaa_usage.as_deref(),
    );
    let color_attachments = [Some(target.get_color_attachment_with_ops(resolve, store))];
    let depth_stencil_attachment = Some(depth.get_attachment(StoreOp::Store));

    let mut render_pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
        label: Some("main_opaque_pass_3d"),
        color_attachments: &color_attachments,
        depth_stencil_attachment,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    let pass_span = diagnostics.pass_span(&mut render_pass, "main_opaque_pass_3d");

    if let Some(viewport) =
        Viewport::from_viewport_and_override(camera.viewport.as_ref(), resolution_override)
    {
        render_pass.set_camera_viewport(&viewport);
    }

    if !opaque_phase.is_empty() {
        #[cfg(feature = "trace")]
        let _opaque_main_pass_3d_span = info_span!("opaque_main_pass_3d").entered();
        if let Err(err) = opaque_phase.render(&mut render_pass, world, view_entity) {
            error!("Error encountered while rendering the opaque phase {err:?}");
        }
    }

    if !alpha_mask_phase.is_empty() {
        #[cfg(feature = "trace")]
        let _alpha_mask_main_pass_3d_span = info_span!("alpha_mask_main_pass_3d").entered();
        if let Err(err) = alpha_mask_phase.render(&mut render_pass, world, view_entity) {
            error!("Error encountered while rendering the alpha mask phase {err:?}");
        }
    }

    if let (Some(skybox_pipeline), Some(SkyboxBindGroup(skybox_bind_group))) =
        (skybox_pipeline, skybox_bind_group)
        && let Some(pipeline) = pipeline_cache.get_render_pipeline(skybox_pipeline.0)
    {
        render_pass.set_render_pipeline(pipeline);
        render_pass.set_bind_group(
            0,
            &skybox_bind_group.0,
            &[view_uniform_offset.offset, skybox_bind_group.1],
        );
        render_pass.draw(0..3, 0..1);
    }

    pass_span.end(&mut render_pass);
}
