#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
import math
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from scene.gaussian_model import GaussianModel
from utils.sh_utils import eval_sh

import numpy as np

def render(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, separate_sh = False, override_color = None, use_trained_exp=False, scale_factor=1):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
 
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height / scale_factor),
        image_width=int(viewpoint_camera.image_width / scale_factor),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug,
        antialiasing=pipe.antialiasing
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    means3D = pc.get_xyz
    means2D = screenspace_points
    opacity = pc.get_opacity

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None

    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        scales = pc.get_scaling
        rotations = pc.get_rotation

    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    shs = None
    colors_precomp = None
    if override_color is None:
        if pipe.convert_SHs_python:
            shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree+1)**2)
            dir_pp = (pc.get_xyz - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1))
            dir_pp_normalized = dir_pp/dir_pp.norm(dim=1, keepdim=True)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        else:
            if separate_sh:
                dc, shs = pc.get_features_dc, pc.get_features_rest
            else:
                shs = pc.get_features
    else:
        colors_precomp = override_color

    # Rasterize visible Gaussians to image, obtain their radii (on screen). 
    if separate_sh:
        rendered_image, radii, means2D, depth_image = rasterizer(
            means3D = means3D,
            means2D = means2D,
            dc = dc,
            shs = shs,
            colors_precomp = colors_precomp,
            opacities = opacity,
            scales = scales,
            rotations = rotations,
            cov3D_precomp = cov3D_precomp)
    else:
        rendered_image, radii, means2D, depth_image = rasterizer(
            means3D = means3D,
            means2D = means2D,
            shs = shs,
            colors_precomp = colors_precomp,
            opacities = opacity,
            scales = scales,
            rotations = rotations,
            cov3D_precomp = cov3D_precomp)
        
    # ============================================ #
    # per generare la view point space necessaria al calcolo del residuo
    # points 3D in shape [N, 3]
    points_world = pc.get_xyz

    # 1. Trasformazione in viewspace (spazio della camera)
    # viewmatrix: [4,4], punti omogenei
    points_h = torch.cat([points_world, torch.ones(points_world.shape[0], 1, device="cuda")], dim=1)  # [N,4]
    points_camera = points_h @ raster_settings.viewmatrix # [N,4]

    # 2. Proiezione nello spazio normalizzato
    points_proj = points_camera @ raster_settings.projmatrix
    w = points_proj[:,3:4]
    points_ndc = points_proj[:,:3] / w

    # filtro definitivo x/y/z in NDC
    mask_ndc = (points_ndc[:,0] >= -1) & (points_ndc[:,0] <= 1) & \
               (points_ndc[:,1] >= -1) & (points_ndc[:,1] <= 1) & \
               (points_ndc[:,2] >= -1) & (points_ndc[:,2] <= 1)
    
    points_ndc = torch.where(mask_ndc.unsqueeze(1), points_ndc, torch.tensor(float('nan'), device=points_ndc.device))

    # 3. Conversione in pixel
    H = raster_settings.image_height
    W = raster_settings.image_width

    x_pix = (points_ndc[:,0] + 1) * 0.5 * W
    y_pix = (1 - (points_ndc[:,1] + 1) * 0.5) * H

    custom_screenspace_points = torch.stack([x_pix.float(), y_pix.float(), points_ndc[:,2]], dim=1)  # [N,3]
    # ============================================ #

    # Apply exposure to rendered image (training only)
    if use_trained_exp:
        exposure = pc.get_exposure_from_name(viewpoint_camera.image_name)
        rendered_image = torch.matmul(rendered_image.permute(1, 2, 0), exposure[:3, :3]).permute(2, 0, 1) + exposure[:3, 3,   None, None]

    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    rendered_image = rendered_image.clamp(0, 1)

    # ============================================ #
    coords_3d = custom_screenspace_points  # [N,3]
    H, W = raster_settings.image_height, raster_settings.image_width
    device = coords_3d.device

    # Pixel in cui cade ogni gaussiana
    x_pix = torch.clamp(coords_3d[:, 0].round().long(), 0, W - 1)
    y_pix = torch.clamp(coords_3d[:, 1].round().long(), 0, H - 1)

    # Creiamo mappa 2D dei punti medi per pixel
    pixel_map = torch.zeros((H, W, 2), device=device)
    count_map = torch.zeros((H, W, 1), device=device)

    # Accumula coordinate e contatore per pixel
    pixel_map.index_put_(
        (y_pix, x_pix),
        coords_3d[:, :2],
        accumulate=True
    )
    count_map.index_put_(
        (y_pix, x_pix),
        torch.ones((coords_3d.shape[0], 1), device=device),
        accumulate=True
    )

    # Media per pixel
    pixel_map = pixel_map / torch.clamp(count_map, min=1.0)

    # Calcolo gradiente finito usando torch.roll
    dx = torch.roll(pixel_map[:, :, 0], shifts=-1, dims=1) - torch.roll(pixel_map[:, :, 0], shifts=1, dims=1)
    dy = torch.roll(pixel_map[:, :, 1], shifts=-1, dims=0) - torch.roll(pixel_map[:, :, 1], shifts=1, dims=0)

    # Tangente ortogonale al gradiente
    tangent_map = torch.stack([-dy, dx], dim=-1)  # [H,W,2]
    tangent_map = tangent_map / (torch.norm(tangent_map, dim=-1, keepdim=True) + 1e-8)

    # Assegna a ogni gaussiana la tangente del pixel corrispondente
    tangent_new = tangent_map[y_pix, x_pix]  # [N,2]
    tangent_new = torch.cat([tangent_new, torch.zeros((coords_3d.shape[0],1), device=device)], dim=1)  # [N,3]

    # Normalizzazione e blending
    tangent_new = tangent_new / (torch.norm(tangent_new, dim=1, keepdim=True) + 1e-8)
    alpha = 0.1
    pc._tangent = (1-alpha) * pc._tangent + alpha * tangent_new
    pc._tangent = pc._tangent / (torch.norm(pc._tangent, dim=1, keepdim=True) + 1e-8)
    # ============================================ #

    out = {
        "render": rendered_image,
        "custom_viewspace_points": custom_screenspace_points,
        "viewspace_points": screenspace_points,
        "visibility_filter" : (radii > 0).nonzero(),
        "radii": radii,
        "depth": depth_image
        }

    return out

def stats(obj):
    min_val = obj.min()
    max_val = obj.max()
    mean_val = obj.mean()
    var_val = obj.var()

    print(f"{str(obj)} stats - min:", min_val.item(),
        "max:", max_val.item(),
        "mean:", mean_val.item(),
        "var:", var_val.item())