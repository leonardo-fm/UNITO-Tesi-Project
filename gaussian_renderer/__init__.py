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
import torch.nn.functional as F
import math
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from gsplat import project_gaussians_2d_scale_rot, rasterize_gaussians_sum
from scene.gaussian_model import GaussianModel
from utils.sh_utils import eval_sh

import numpy as np

def render(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, USE_CUSTOM_MODEL, scaling_modifier = 1.0, separate_sh = False, override_color = None, use_trained_exp=False, scale_factor=1):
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

    if USE_CUSTOM_MODEL:
        # ============================================ #
        # per generare la view point space necessaria al calcolo del residuo
        # points 3D in shape [N, 3]
        C, H, W = rendered_image.shape

        x_pix = means2D[:, 0].clamp(0, W-1)
        y_pix = means2D[:, 1].clamp(0, H-1)

        points_world = pc.get_xyz

        custom_screenspace_points = torch.stack([x_pix, y_pix, points_world[:,2]], dim=1)  # [N,3] !!!OCCHIO LA PROFONDITÀ È GLOBALE! QUINDI NON È CORRETTA LOCALMENTE!!!
        # ============================================ #

        # ============================================ #
        # calcoliamo la cov2D partendo dai valori e di conseguenza creiamo il pacchetto necessario per image-gs
        if pipe.compute_cov3D_python:
            cov3D = cov3D_precomp
        else:
            cov3D = build_cov3D(scales, rotations)

        focal_x = raster_settings.image_width / (2.0 * tanfovx)
        focal_y = raster_settings.image_height / (2.0 * tanfovy)

        cov2D = compute_cov2D(means3D, focal_x, focal_y, tanfovx, tanfovy, cov3D, viewpoint_camera.world_view_transform)
        # ============================================ #

    # Apply exposure to rendered image (training only)
    if use_trained_exp:
        exposure = pc.get_exposure_from_name(viewpoint_camera.image_name)
        rendered_image = torch.matmul(rendered_image.permute(1, 2, 0), exposure[:3, :3]).permute(2, 0, 1) + exposure[:3, 3,   None, None]

    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    rendered_image = rendered_image.clamp(0, 1)

    if USE_CUSTOM_MODEL:
        # ============================================ #
        #### PRIMA PARTE: GENERARE TANGENTI AL GRADIENTE PER OGNI PIXEL ####   
        # Assicuriamoci che l'immagine abbia dimensione [1,C,H,W]
        img = rendered_image.unsqueeze(0).float()  # [1,3,H,W] se RGB

        # Calcolo della luminanza
        luminance = 0.2126 * img[:,0:1,...] + 0.7152 * img[:,1:2,...] + 0.0722 * img[:,2:3,...]  # [1,1,H,W]

        # Kernel convoluzionali per derivata finita 8-neighbors più equilibrati su x e y
        kernel_dx = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=torch.float32, device="cuda").view(1,1,3,3)
        kernel_dy = torch.tensor([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=torch.float32, device="cuda").view(1,1,3,3)

        # Convolviamo ciascun canale separatamente
        grad_x = F.conv2d(luminance, kernel_dx, padding=1)  # [1,1,H,W]
        grad_y = F.conv2d(luminance, kernel_dy, padding=1)  # [1,1,H,W]

        # Media ponderata sui canali senza annullare i segni
        grad_x = torch.sign(grad_x) * grad_x.abs().mean(dim=1, keepdim=True)  # [1,1,H,W]
        grad_y = torch.sign(grad_y) * grad_y.abs().mean(dim=1, keepdim=True)  # [1,1,H,W]

        # Tangente ortogonale al gradiente (non ancora vero)
        tangent = torch.cat([grad_x, grad_y], dim=1)  # [1,2,H,W]
        tangent = tangent / (torch.norm(tangent, dim=1, keepdim=True) + 1e-8)  # normalizzazione

        # [2,H,W] finale
        tangent_map = tangent.squeeze(0) # [2, 204, 308]

        #### SECONDA PARTE: PORTARE DA 2D LOCALE A 3D GLOBALE ####
        # Convertiamo le componenti in NDC [-1,1]
        dx = tangent_map[0] * 2 / (W - 1)
        dy = tangent_map[1] * 2 / (H - 1)

        # Costruisci il vettore tangente
        tangent_clip = torch.stack([dx, dy, torch.zeros_like(dx)], dim=-1)  # [H,W,3]
        tangent_clip = tangent_clip.reshape(-1, 3)#.T  # [H*W,3]

        # Trasformiamo da view space a world space
        tangent_world = torch.inverse(raster_settings.viewmatrix[:3, :3]) @ tangent_clip.T  # [H*W, 3]
        tangent_world = tangent_world.T #[:3, :].T  # scartiamo w [N, 3]

        #### TERZA PARTE: NORMALIZZAZIONE E ALPHA BLENDING DELLE TANGENTI VISIBILI ####
        # Ottieni coordinate pixel delle gaussiane attive
        x_pix = custom_screenspace_points[:, 0].long()
        y_pix = custom_screenspace_points[:, 1].long()

        # Porta tangent_world in formato [H, W, 3]
        tangent_world_map = tangent_world.view(H, W, 3)

        # Lookup: per ogni gaussiana prendi il vettore del suo pixel
        tangent_new_all = tangent_world_map[y_pix, x_pix]  # [N, 3]

        # Ottieni indici delle gaussiane attive
        active_idx = (radii > 0).nonzero(as_tuple=True)[0]  # [N_attive]

        # Estrai le tangenti solo per gli indici attivi
        tangent_new_active = tangent_new_all[active_idx]  # [N_attive, 3]

        # Alpha blending solo sulle gaussiane attive
        updated_tangent = pc._tangent.clone()
        alpha = 0.1  
        updated_tangent[active_idx] = (1 - alpha) * pc._tangent[active_idx] + alpha * tangent_new_active
        pc._tangent = updated_tangent.detach()
        # ============================================ #
    
    image_gs_data = {
        "means2D": means2D,
        "cov2D": cov2D
    }

    out = {
        "render": rendered_image,
        "custom_viewspace_points": custom_screenspace_points if USE_CUSTOM_MODEL else None,
        "viewspace_points": screenspace_points,
        "visibility_filter" : (radii > 0).nonzero(),
        "radii": radii,
        "depth": depth_image,
        "image_gs_data": image_gs_data
        }

    return out

def build_cov3D(scales, rotations):
    # scales: [N,3]
    # rotations: [N,4] quaternion

    R = quat_to_rotmat(rotations)              # [N,3,3]
    S = torch.zeros(R.shape[0], 3, 3, device=scales.device)
    S[:,0,0] = scales[:,0] ** 2
    S[:,1,1] = scales[:,1] ** 2
    S[:,2,2] = scales[:,2] ** 2

    Sigma3D = R @ S @ R.transpose(-1, -2)
    return Sigma3D

def quat_to_rotmat(q):
    # q: [N,4] (w, x, y, z)
    w, x, y, z = q[:,0], q[:,1], q[:,2], q[:,3]

    ww, xx, yy, zz = w*w, x*x, y*y, z*z
    wx, wy, wz = w*x, w*y, w*z
    xy, xz, yz = x*y, x*z, y*z

    R = torch.stack([
        torch.stack([ww+xx-yy-zz, 2*(xy-wz),     2*(xz+wy)], dim=-1),
        torch.stack([2*(xy+wz),     ww-xx+yy-zz,  2*(yz-wx)], dim=-1),
        torch.stack([2*(xz-wy),     2*(yz+wx),    ww-xx-yy+zz], dim=-1),
    ], dim=-2)

    return R

def compute_cov2D(mean, focal_x, focal_y, tan_fovx, tan_fovy, cov3D, viewmatrix):
    """
    mean:     [N,3]
    cov3D:    [N,3,3]
    viewmatrix: [4,4] o [N,4,4]
    """

    # se viewmatrix è unica per batch
    if viewmatrix.dim() == 2:
        viewmatrix = viewmatrix.unsqueeze(0).expand(mean.shape[0], -1, -1)

    # transformPoint4x3
    mean_h = torch.cat([mean, torch.ones((mean.shape[0], 1), device=mean.device, dtype=mean.dtype)], dim=1)

    t = (viewmatrix @ mean_h.unsqueeze(-1)).squeeze(-1)

    x, y, z = t[:, 0], t[:, 1], t[:, 2]

    # clamp perspective domain (EWA correction)
    limx = 1.3 * tan_fovx
    limy = 1.3 * tan_fovy

    txz = x / z
    tyz = y / z

    x = torch.clamp(txz, -limx, limx) * z
    y = torch.clamp(tyz, -limy, limy) * z

    # Jacobian J
    J = torch.zeros((mean.shape[0], 3, 3), device=mean.device, dtype=mean.dtype)

    J[:, 0, 0] = focal_x / z
    J[:, 0, 2] = -(focal_x * x) / (z * z)

    J[:, 1, 1] = focal_y / z
    J[:, 1, 2] = -(focal_y * y) / (z * z)

    # W matrix (camera rotation)
    W = viewmatrix[:, :3, :3]

    # T = W @ J
    T = torch.matmul(W, J)

    # Vrk (3D covariance)
    Vrk = cov3D

    # cov = T^T * Vrk^T * T
    cov = torch.matmul(T.transpose(-1, -2),
           torch.matmul(Vrk.transpose(-1, -2), T))

    # return compressed 2D covariance (xx, xy, yy)
    cov2d = torch.stack([
        cov[:, 0, 0],
        cov[:, 0, 1],
        cov[:, 1, 1]
    ], dim=-1)

    return cov2d

def in_frustum(mean, viewmatrix, z_thresh=0.2):
    """
    mean: [N,3]
    viewmatrix: [4,4] o [N,4,4]
    """

    if viewmatrix.dim() == 2:
        viewmatrix = viewmatrix.unsqueeze(0).expand(mean.shape[0], -1, -1)

    mean_h = torch.cat(
        [mean, torch.ones((mean.shape[0], 1), device=mean.device, dtype=mean.dtype)],
        dim=1
    )

    # p_view = transformPoint4x3
    p_view = torch.bmm(
        viewmatrix[:, :3, :4],
        mean_h.unsqueeze(-1)
    ).squeeze(-1)

    # frustum condition (identica al C++)
    mask = p_view[:, 2] > z_thresh

    return mask, p_view

def render2D(model_2d, H, W, pipe=None, bg=None, separate_sh=False):
    xy = model_2d.xy
    scale = model_2d.scale
    rot = model_2d.rotation
    feat = model_2d.color
    opacity = model_2d.opacity

    tile_bounds = ((W + 15)//16, (H + 15)//16, 1)

    xy2d, radii, conics, num_tiles = project_gaussians_2d_scale_rot(xy, scale, rot, H, W, tile_bounds)

    img = rasterize_gaussians_sum(xy2d, radii, conics, num_tiles, feat, H, W, 16, 16, True)

    img = img.view(1, H, W, feat.shape[-1]).permute(0, 3, 1, 2).contiguous()

    return {"render": img.squeeze(0)}