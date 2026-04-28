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

import os
import torch
import torch.nn as nn
from random import randint
from utils.loss_utils import l1_loss, ssim
from gaussian_renderer import render, render2D, network_gui
import sys
from scene import Scene, GaussianModel
from utils.general_utils import safe_state, get_expon_lr_func
import uuid
from tqdm import tqdm
from utils.image_utils import psnr
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams
from autoencoder.model import BicubicSR, BicubicSR_old, bicubic_resize, BicubicSR_AI
from PIL import Image
import torch.nn.functional as F
from torchvision import transforms
import random
import math
import numpy as np
from autoencoder import cnn_model
import matplotlib.pyplot as plt

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False

try:
    from fused_ssim import fused_ssim
    FUSED_SSIM_AVAILABLE = True
except:
    FUSED_SSIM_AVAILABLE = False

try:
    from diff_gaussian_rasterization import SparseGaussianAdam
    SPARSE_ADAM_AVAILABLE = True
except:
    SPARSE_ADAM_AVAILABLE = False

def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from):

    if not SPARSE_ADAM_AVAILABLE and opt.optimizer_type == "sparse_adam":
        sys.exit(f"Trying to use sparse adam but it is not installed, please install the correct rasterizer using pip install [3dgs_accel].")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    autoencoder = BicubicSR_AI().to(device)
    optimizer_autoencoder = torch.optim.Adam(autoencoder.parameters(), lr=1e-4)
    torch.autograd.set_detect_anomaly(True)

    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)
    gaussians = GaussianModel(dataset.sh_degree, opt.optimizer_type)
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    use_sparse_adam = opt.optimizer_type == "sparse_adam" and SPARSE_ADAM_AVAILABLE 
    depth_l1_weight = get_expon_lr_func(opt.depth_l1_weight_init, opt.depth_l1_weight_final, max_steps=opt.iterations)

    viewpoint_stack = scene.getTrainCameras().copy()
    viewpoint_indices = list(range(len(viewpoint_stack)))
    ema_loss_for_log = 0.0
    ema_Ll1depth_for_log = 0.0

    USE_CUSTOM_MODEL = True # PER SELEZIONARE SE FARE ADDESTRAMENTO NORMALE O MENO
    scale_factor = 8 if USE_CUSTOM_MODEL else 1 # MODIFICARE QUI L'AUMENTO DI RENDERING
    original_size = viewpoint_stack[0].original_image.shape[-2:]
    model = cnn_model.ProgressiveCNN_HR_SR(in_channels=4, num_features=8, num_blocks=2, kernel_size=3, scale_factor=scale_factor, final_size=original_size).cuda()
    residual_threshold = 0.8 # 1 ci basiamo statisticamente solo sul residuo, 0 tutte
    depth_balance = 0.8 # 1 non contntiamo depth, 0 contiamo solo depth 
    print(f"[PARAMETRI]\n|scale_factor={scale_factor}\n|residual_threshold={residual_threshold}\n|depth_balance={depth_balance}")

    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1
    for iteration in range(first_iter, opt.iterations + 1):
        if network_gui.conn == None:
            network_gui.try_connect()
        while network_gui.conn != None:
            try:
                net_image_bytes = None
                custom_cam, do_training, pipe.convert_SHs_python, pipe.compute_cov3D_python, keep_alive, scaling_modifer = network_gui.receive()
                if custom_cam != None:
                    net_image = render(custom_cam, gaussians, pipe, background, scaling_modifier=scaling_modifer, use_trained_exp=dataset.train_test_exp, separate_sh=SPARSE_ADAM_AVAILABLE)["render"]
                    net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())
                network_gui.send(net_image_bytes, dataset.source_path)
                if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                    break
            except Exception as e:
                network_gui.conn = None

        iter_start.record()

        gaussians.update_learning_rate(iteration)

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
            viewpoint_indices = list(range(len(viewpoint_stack)))
        rand_idx = randint(0, len(viewpoint_indices) - 1)
        viewpoint_cam = viewpoint_stack.pop(rand_idx)
        vind = viewpoint_indices.pop(rand_idx)

        # Render
        if (iteration - 1) == debug_from:
            pipe.debug = True

        bg = torch.rand((3), device="cuda") if opt.random_background else background

        render_pkg = render(viewpoint_cam, gaussians, pipe, bg, USE_CUSTOM_MODEL, use_trained_exp=dataset.train_test_exp, separate_sh=SPARSE_ADAM_AVAILABLE, scale_factor=scale_factor)
        image, viewspace_point_tensor, visibility_filter, radii, depth_map = render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"], render_pkg["depth"]

        ### Render 2D ###
        #if iteration == 100:
        #    model_2D = build_2d_training_state(gaussians, render_pkg["image_gs_data"])
        #    a = train_single_view_2d(model_2D, pipe, bg, viewpoint_cam.original_image.cuda())
        ### ========= ###

        if (USE_CUSTOM_MODEL):
            #### UPSCALE FUNC ####
            upscale_result = upscale_function(render_pkg, gaussians, viewpoint_cam, scale_factor, original_size, model)
            image = upscale_result["image"]
            residuals_map = upscale_result["residuals_map"]

        if viewpoint_cam.alpha_mask is not None:
            alpha_mask = viewpoint_cam.alpha_mask.cuda()
            image = image * alpha_mask

        # Loss
        sr_image = image
        gt_image = viewpoint_cam.original_image.cuda()

        Ll1 = l1_loss(sr_image, gt_image)

        #if (USE_CUSTOM_MODEL): # refuso di quando facevo compressed sensing
        #    mask = torch.rand(viewpoint_cam.original_image.shape[-2:]) < 0.05
        #    mask = mask.unsqueeze(0).expand(viewpoint_cam.original_image.shape[0], -1, -1)
        #    Ll1 = l1_loss(sr_image[mask], gt_image[mask])
        #else:
        
        if FUSED_SSIM_AVAILABLE:
            ssim_value = fused_ssim(sr_image.unsqueeze(0), gt_image.unsqueeze(0))
        else:
            ssim_value = ssim(sr_image, gt_image)

        # Loss function
        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_value)
                
        # Depth regularization
        Ll1depth_pure = 0.0
        if depth_l1_weight(iteration) > 0 and viewpoint_cam.depth_reliable:
            invDepth = render_pkg["depth"]
            mono_invdepth = viewpoint_cam.invdepthmap.cuda()
            depth_mask = viewpoint_cam.depth_mask.cuda()

            Ll1depth_pure = torch.abs((invDepth  - mono_invdepth) * depth_mask).mean()
            Ll1depth = depth_l1_weight(iteration) * Ll1depth_pure 
            loss += Ll1depth
            Ll1depth = Ll1depth.item()
        else:
            Ll1depth = 0

        loss.backward()

        iter_end.record()

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            #ema_Ll1depth_for_log = 0.4 * Ll1depth + 0.6 * ema_Ll1depth_for_log
            ema_psnr_for_log = 10 * torch.log10(1**2 / F.mse_loss(sr_image, gt_image))

            if iteration % 10 == 0:
                postfix_dict = {
                    "Loss": f"{ema_loss_for_log:.5f}",
                    #"Depth Loss": f"{ema_Ll1depth_for_log:.7f}",
                    "PSNR": f"{ema_psnr_for_log:.2f}",
                    "NG": f"{gaussians.get_xyz.shape[0]}"
                }
                progress_bar.set_postfix(postfix_dict)
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            #if USE_CUSTOM_MODEL and iteration % 300 == 0:
            #    generate_rotation_video(gaussians, scene, pipe, bg, original_size, model, USE_CUSTOM_MODEL, scale_factor=scale_factor, show_residuals=False, show_depth_map=False)
            #    #visualize_gradient(render_pkg, tangent=True, sample_step=2, vector_scale=0.4)
            #    #generate_tangent_field(render_pkg, gaussians, viewpoint_cam, tangent=False, sample_step=2, vector_scale=0.2)
            #    #save_pixel_debug(render_pkg["custom_viewspace_points"], render_pkg["render"])
            #    #evaluate_dataset(scene, render, pipe, bg, USE_CUSTOM_MODEL)
            #    #visualize_gradient_hr(render_pkg, gaussians, viewpoint_cam, scale_factor, tangent=True, sample_step=10, vector_scale=1.0)
            #    sys.exit(0)

            # Log and save
            # si rompe per via del pezzo in più di tangent
            #training_report(tb_writer, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, render, (pipe, background, 1., SPARSE_ADAM_AVAILABLE, None, dataset.train_test_exp), dataset.train_test_exp)
            if (iteration in saving_iterations):
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                #scene.save(iteration)  
                evaluate_dataset(scene, render, pipe, bg, USE_CUSTOM_MODEL)
                ######################## SALVIAMO ANCHE IL VIDEO QUI ########################
                generate_rotation_video(gaussians, scene, pipe, bg, original_size, model, USE_CUSTOM_MODEL, scale_factor=scale_factor, show_residuals=False, show_depth_map=True)
                if USE_CUSTOM_MODEL:
                    #generate_tangent_field(render_pkg, gaussians, viewpoint_cam, tangent=False, sample_step=2, vector_scale=0.2)
                    sys.exit(0)

            # Densification
            if iteration < opt.densify_until_iter:
                # Keep track of max radii in image-space for pruning
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)
                reset_opacity = iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians_residual = compute_gaussian_residual(residuals_map, render_pkg, gaussians, depth_balance=depth_balance) if False else None
                    gaussians.densify_and_prune(opt.densify_grad_threshold, 0.005, scene.cameras_extent, size_threshold, radii, gaussians_residual, residual_threshold, False)

                if reset_opacity:
                    gaussians.reset_opacity()
                    start_wait_opacity_reset = True

            # Optimizer step
            if iteration < opt.iterations:
                gaussians.exposure_optimizer.step()
                gaussians.exposure_optimizer.zero_grad(set_to_none = True)
                if use_sparse_adam:
                    visible = radii > 0
                    gaussians.optimizer.step(visible, radii.shape[0])
                    gaussians.optimizer.zero_grad(set_to_none = True)
                else:
                    gaussians.optimizer.step()
                    gaussians.optimizer.zero_grad(set_to_none = True)

            if (iteration in checkpoint_iterations):
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")

def prepare_output_and_logger(args):    
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str=os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])
        
    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer

def training_report(tb_writer, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations, scene : Scene, renderFunc, renderArgs, train_test_exp):
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/l1_loss', Ll1.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)

    # Report test and samples of training set
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        validation_configs = ({'name': 'test', 'cameras' : scene.getTestCameras()}, 
                              {'name': 'train', 'cameras' : [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 30, 5)]})

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                for idx, viewpoint in enumerate(config['cameras']):
                    image = torch.clamp(renderFunc(viewpoint, scene.gaussians, *renderArgs)["render"], 0.0, 1.0)
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    if train_test_exp:
                        image = image[..., image.shape[-1] // 2:]
                        gt_image = gt_image[..., gt_image.shape[-1] // 2:]
                    if tb_writer and (idx < 5):
                        tb_writer.add_images(config['name'] + "_view_{}/render".format(viewpoint.image_name), image[None], global_step=iteration)
                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(config['name'] + "_view_{}/ground_truth".format(viewpoint.image_name), gt_image[None], global_step=iteration)
                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()
                psnr_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])          
                print("\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(iteration, config['name'], l1_test, psnr_test))
                if tb_writer:
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)

        if tb_writer:
            tb_writer.add_histogram("scene/opacity_histogram", scene.gaussians.get_opacity, iteration)
            tb_writer.add_scalar('total_points', scene.gaussians.get_xyz.shape[0], iteration)
        torch.cuda.empty_cache()

### 2DGS ###

class Gaussian2DSet(nn.Module):
    def __init__(self, xy, color, opacity, scale, rotation):
        super().__init__()

        # parametri ottimizzabili nel training 2D
        self.xy = nn.Parameter(xy)          # [N,2]
        self.color = nn.Parameter(color)    # [N,3]
        self.opacity = nn.Parameter(opacity)
        self.scale = nn.Parameter(scale)
        self.rotation = nn.Parameter(rotation)
    
    @property
    def get_opacity(self):
        return self.opacity

    @property
    def get_scaling(self):
        return self.scale

    @property
    def get_features(self):
        return self.color

    def parameters_2d(self):
        return [self.means3D, self.color, self.opacity, self.scale, self.rotation]

def build_2d_training_state(gaussians, image_gs_data):
    
    means2D = image_gs_data["means2D"]
    cov2D = image_gs_data["cov2D"]

    stats(means2D)
    stats(cov2D)

    scale, rot = extract_sr_from_cov2D(cov2D)

    # fotometria
    opacity = gaussians.get_opacity.clone().detach()

    color = gaussians.get_features.clone().detach()
    if color.dim() == 3:
        color = color[:, 0, :]
    color = color.view(color.shape[0], -1)

    model_2d = Gaussian2DSet(
        xy=means2D.cuda(),
        color=color.cuda(),
        opacity=opacity.cuda(),
        scale=scale.cuda(),
        rotation=rot.cuda()
    )

    return model_2d

def extract_sr_from_cov2D(cov2D):
    """
    cov2D: [N, 3] -> (xx, xy, yy)

    returns:
        scale: [N,2]  (sqrt eigenvalues)
        rot:   [N,2,2] eigenvectors (rotation basis)
    """

    a = cov2D[:, 0]
    b = cov2D[:, 1]
    c = cov2D[:, 2]

    cov = torch.stack([
        torch.stack([a, b], dim=-1),
        torch.stack([b, c], dim=-1)
    ], dim=-2)  # [N,2,2]

    # eigen decomposition (simmetriche → stabile)
    eigvals, eigvecs = torch.linalg.eigh(cov)

    # sicurezza numerica
    eigvals = torch.clamp(eigvals, min=1e-8)

    scale = torch.sqrt(eigvals)  # deviazioni standard

    rot = eigvecs  # colonne = direzioni principali

    return scale, rot

def train_single_view_2d(model_2d, pipe, bg, target_image, iterations=500):

    optimizer = torch.optim.Adam(model_2d.parameters_2d(), lr=1e-3)

    for it in range(iterations):

        H, W = target_image.shape[1:]
        render2D_pkg = render2D(model_2d, H, W, pipe, bg, separate_sh=SPARSE_ADAM_AVAILABLE)
        pred = render2D_pkg["render"]

        loss_l1 = torch.abs(pred - target_image).mean()
        loss = loss_l1

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return model_2d

### UPSCALE ###
def upscale_function(render_pkg, gaussians, camera, scale_factor, original_size, model):
    ##### UPSCALE #####
    #result = cnn_upscale(render_pkg, model)
    #result = tangent_upscale(render_pkg, gaussians, camera, scale_factor, original_size)
    result = bicubic_upscale_with_gt(render_pkg, camera, scale_factor)
    return result

def bicubic_upscale_with_gt(render_pkg, camera, scale_factor):
    # immagine low-res renderizzata [C, H, W]
    image_lr = render_pkg["render"]
    depth_lr = render_pkg["depth"]

    # ground truth originale [C, H_gt, W_gt]
    image_gt = camera.original_image

    C, H, W = image_lr.shape
    _, H_gt, W_gt = image_gt.shape

    # upscale bicubico della render
    image_hr = F.interpolate(image_lr.unsqueeze(0), size=(H_gt, W_gt), mode='bicubic', align_corners=False)[0]
    depth_hr = F.interpolate(depth_lr.unsqueeze(0), size=(H_gt, W_gt), mode='bicubic', align_corners=False)[0]

    # assicurarsi che GT sia nello stesso device e range
    image_gt = image_gt.to(image_hr.device)

    # residual rispetto alla GT
    residuals_map = (image_hr - image_gt).abs()

    # riduzione canali a mappa scalare
    residuals_map = residuals_map.mean(0, keepdim=True)

    return {"image": image_hr, "residuals_map": residuals_map, "depth_map": depth_hr}

def tangent_upscale_first_order(render_pkg, gaussians, camera, scale_factor, original_size):
    alpha = 1

    # immagine low-res [C,H,W]
    image_lr = render_pkg["render"]  
    C, H, W = image_lr.shape

    # upscaling dimensioni
    Hh, Wh = original_size

    # base: upsample bilineare (serve come I(x))
    image_up = F.interpolate(image_lr.unsqueeze(0), size=(Hh, Wh), mode='bilinear', align_corners=False)[0]

    # griglia high-res
    ys, xs = torch.meshgrid(
        torch.arange(Hh, device=image_lr.device),
        torch.arange(Wh, device=image_lr.device),
        indexing='ij'
    )

    # coordinate low-res corrispondenti
    xs_lr = xs.float() / scale_factor
    ys_lr = ys.float() / scale_factor

    # indice intero (pixel base)
    x0 = xs_lr.long().clamp(0, W - 1)
    y0 = ys_lr.long().clamp(0, H - 1)

    # delta locale (δ)
    dx = xs_lr - x0.float()
    dy = ys_lr - y0.float()

    # recupero gradiente
    grad = build_gradient_map(render_pkg, gaussians, camera)
    gx = grad[..., 0]
    gy = grad[..., 1]

    # campiona gradiente nei pixel base
    gx_sample = gx[y0, x0]
    gy_sample = gy[y0, x0]

    # espandi su canali
    gx_sample = gx_sample.unsqueeze(0)
    gy_sample = gy_sample.unsqueeze(0)

    # applica sviluppo lineare
    image_hr = image_up + alpha * (gx_sample * dx.unsqueeze(0) + gy_sample * dy.unsqueeze(0))

    # residual (quanto il gradiente modifica il valore)
    residuals_map = (gx_sample * dx.unsqueeze(0) + gy_sample * dy.unsqueeze(0)).abs()
    
    # normalization
    min_val = residuals_map.min()
    max_val = residuals_map.max()

    residuals_map = (residuals_map - min_val) / (max_val - min_val + 1e-8)

    return {"image": image_hr, "residuals_map": residuals_map}

def tangent_upscale(render_pkg, gaussians, camera, scale_factor, original_size):
    alpha = 1.0
    image_lr = render_pkg["render"]  # [C,H,W]
    C, H, W = image_lr.shape
    Hh, Wh = original_size
    device = image_lr.device

    # gaussiane visibili
    visible = render_pkg["visibility_filter"].squeeze(1)
    points_view = render_pkg["custom_viewspace_points"][visible]  # [N,3]
    xy = points_view[:, :2]  # [N,2]
    N = xy.shape[0]

    # gradiente 3D proiettato sul piano
    grad_map = build_gradient_map(render_pkg, gaussians, camera)
    gx = grad_map[..., 0]
    gy = grad_map[..., 1]

    # estrai gradiente alle posizioni delle gaussiane
    x_idx = xy[:, 0].long().clamp(0, W-1)
    y_idx = xy[:, 1].long().clamp(0, H-1)
    gx_i = gx[y_idx, x_idx]  # [N]
    gy_i = gy[y_idx, x_idx]  # [N]

    # colore LR alle posizioni delle gaussiane
    color_i = image_lr[:, y_idx, x_idx]  # [C,N]

    # footprint radius (in pixel LR)
    r = 1.0

    # costruzione offset HR per ogni gaussiana
    scale = scale_factor
    x_hr = (xy[:, 0] * scale).unsqueeze(1)  # [N,1]
    y_hr = (xy[:, 1] * scale).unsqueeze(1)  # [N,1]

    # costruzione finestra HR locale
    window = torch.arange(-r*scale, r*scale+1, device=device)
    wx, wy = torch.meshgrid(window, window, indexing='ij')
    wx = wx.flatten().unsqueeze(0)  # [1, K]
    wy = wy.flatten().unsqueeze(0)  # [1, K]
    K = wx.shape[1]                  # numero di elementi nella finestra HR

    # posizioni HR assolute
    xs_hr = (x_hr + wx).long()  # [N,K]
    ys_hr = (y_hr + wy).long()  # [N,K]
    xs_hr = xs_hr.clamp(0, Wh-1)
    ys_hr = ys_hr.clamp(0, Hh-1)

    # offset in pixel LR
    dx = (xs_hr.float()/scale - xy[:, 0].unsqueeze(1))  # [N,K]
    dy = (ys_hr.float()/scale - xy[:, 1].unsqueeze(1))  # [N,K]

    # correzione tangente
    tangent = alpha * (gx_i.unsqueeze(1) * dx + gy_i.unsqueeze(1) * dy)  # [N,K]

    # peso gaussiano
    dist2 = dx**2 + dy**2
    weight = torch.exp(-dist2 / (2*r**2))  # [N,K]

    # contributi colore HR
    contrib = color_i.unsqueeze(2) + tangent.unsqueeze(0)  # [C,N,K]

    # flatten per scatter_add
    xs_flat = xs_hr.flatten()
    ys_flat = ys_hr.flatten()
    weight_flat = weight.flatten()
    tangent_flat = tangent.flatten()
    contrib_flat = contrib.permute(1,0,2).reshape(N*C, -1)  # [N*C, K]
    ys_flat_repeat = ys_flat.repeat(C)
    xs_flat_repeat = xs_flat.repeat(C)
    channel_idx = torch.arange(C, device=device).unsqueeze(1).repeat(1,N*K).flatten()

    # inizializzazione output
    image_hr = torch.zeros((C,Hh,Wh), device=device)
    residuals_map = torch.zeros((Hh,Wh), device=device)
    weight_map = torch.zeros((Hh,Wh), device=device)

    # scatter_add contributi
    image_hr.index_put_((channel_idx, ys_flat_repeat, xs_flat_repeat),
                        contrib_flat.flatten() * weight_flat.repeat(C), accumulate=True)
    residuals_map.index_put_((ys_flat_repeat[:N*K], xs_flat_repeat[:N*K]),
                             (tangent_flat * weight_flat).repeat(1), accumulate=True)
    weight_map.index_put_((ys_flat, xs_flat), weight_flat, accumulate=True)

    # normalizzazione
    mask = weight_map > 0
    for c in range(C):
        image_hr[c, mask] /= weight_map[mask]
    residuals_map[mask] /= weight_map[mask]

    return {"image": image_hr, "residuals_map": residuals_map}

def build_gradient_map(render_pkg, gaussians, camera):
    C, H, W = render_pkg["render"].shape
    # gaussiane visibili
    visible = render_pkg["visibility_filter"].squeeze(1)

    # posizioni in screen/view space [N,3] -> prendiamo x,y
    points_view = render_pkg["custom_viewspace_points"][visible]
    xy = points_view[:, :2]

    # gradienti associati alle gaussiane visibili [N,2]
    grad = gaussians._tangent[visible]

    # proiezione del gradiente sul piano
    V = camera.world_view_transform
    grad = (V[:3, :3] @ grad.T).T[:, :2]

    # inizializzazione mappe
    grad_map = torch.zeros((H, W, 2), device=xy.device)
    count_map = torch.zeros((H, W, 1), device=xy.device)

    # discretizzazione pixel
    x_pix = xy[:, 0].long()
    y_pix = xy[:, 1].long()

    # clamp per sicurezza
    x_pix = x_pix.clamp(0, W - 1)
    y_pix = y_pix.clamp(0, H - 1)

    # accumulo (splatting semplice)
    grad_map[y_pix, x_pix] += grad
    count_map[y_pix, x_pix] += 1

    # media nei pixel con contributi multipli
    mask = (count_map > 0).squeeze(-1)  # [H, W]

    valid_grad = grad_map[mask]                 # [N, 2]
    valid_count = count_map.squeeze(-1)[mask]   # [N]

    # evitare mismatch: espandi count a [N, 1]
    valid_count = valid_count.unsqueeze(1)

    grad_map[mask] = valid_grad / valid_count # [H, W, 2]

    return grad_map

def cnn_upscale(render_pkg, model):
    image = render_pkg["render"].unsqueeze(0)
    depth = render_pkg["depth"].unsqueeze(0)
    
    # normalizzazione depth
    depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
    
    # caloliamo la mappa per il gradiente del colore
    # color_grad = compute_color_gradient(image)
    image = torch.cat([image, depth], dim=1)
    
    result_cnn = model(image)
    image = result_cnn["image"].squeeze(0)
    residuals_map = result_cnn["residuals_map"].squeeze(0)

    return {"image": image, "residuals_map": residuals_map}

def compute_gaussian_residual(residuals_map, render_out, gaussians, depth_balance=0.5):
    device = residuals_map.device
    H_hr, W_hr = residuals_map.shape[1:]
    H_lr, W_lr = render_out["depth"].shape[1:]

    # ridimensionamento residui HR -> LR mantenendo batch
    residuals_lr = F.interpolate(residuals_map.unsqueeze(0), size=(H_lr, W_lr), mode="bilinear", align_corners=False).squeeze(0)

    # normalizzazione lungo le dimensioni spaziali
    residuals_min = residuals_lr.amin(dim=(1, 2), keepdim=True)
    residuals_max = residuals_lr.amax(dim=(1, 2), keepdim=True)
    residuals_norm = (residuals_lr - residuals_min) / (residuals_max - residuals_min + 1e-8)

    # normalizzazione depth mantenendo batch
    depth_full = render_out["depth"]
    depth_min = depth_full.amin(dim=(1, 2), keepdim=True)
    depth_max = depth_full.amax(dim=(1, 2), keepdim=True)
    depth_norm = (depth_full - depth_min) / (depth_max - depth_min + 1e-8)

    # combinazione residual + depth mantenendo batch
    res_map = (depth_balance * residuals_norm) + ((1 - depth_balance) * depth_norm)
    res_map_min = res_map.amin(dim=(1, 2), keepdim=True)
    res_map_max = res_map.amax(dim=(1, 2), keepdim=True)
    res_map_norm = (res_map - res_map_min) / (res_map_max - res_map_min + 1e-8)

    # gaussiane visibili
    visible_gaussians = render_out["visibility_filter"].squeeze(1)

    # coordinate viewspace dei pixel visibili
    points_view = render_out["custom_viewspace_points"][visible_gaussians]
    x = points_view[:, 0]
    y = points_view[:, 1]

    x_pix = torch.clamp(x.round().long(), 0, W_lr - 1)
    y_pix = torch.clamp(y.round().long(), 0, H_lr - 1)

    # residuo per le gaussiane visibili, prendendo il primo batch [0, :, :]
    residuals_vis = res_map_norm[0, y_pix, x_pix]
    residuals_vis_min = residuals_vis.min()
    residuals_vis_max = residuals_vis.max()
    residuals_vis_norm = (residuals_vis - residuals_vis_min) / (residuals_vis_max - residuals_vis_min + 1e-8)

    # numero totale di gaussiane
    N = gaussians.get_xyz.shape[0]

    # inizializza residui a zero per tutte le gaussiane
    residuals_all = torch.zeros(N, device=device)

    # assegna i residui solo alle gaussiane visibili
    residuals_all[visible_gaussians] = residuals_vis_norm

    # punti 3D di tutte le gaussiane
    points3D = gaussians.get_xyz

    # indice della gaussiana
    ids = torch.arange(N, device=device)

    # tensore finale: (x, y, z, residuo, id)
    gaussians_residual = torch.cat([points3D, residuals_all.unsqueeze(1), ids.unsqueeze(1)], dim=1)
    return gaussians_residual

### VISUALIZATION ##
def generate_rotation_video(gaussians, scene, pipe, bg, original_size, model, USE_CUSTOM_MODEL, scale_factor=1.0, radius=1.0, height=0.0, fps=30, show_residuals=False, show_depth_map=False):    
    print("Generating video")
    test_cameras = scene.getTestCameras()
    frames = []
    if len(test_cameras) == 0:
        test_cameras = scene.getTrainCameras()
        test_cameras = test_cameras[::13] # prendiamo 1 ogni 13

    for viewpoint_cam in test_cameras:
        
        # Render della scena
        render_np = render(viewpoint_cam, gaussians, pipe, bg, USE_CUSTOM_MODEL, scale_factor=scale_factor)
        image = render_np["render"]
        depth_map = render_np["depth"]

        ### UPSCALE FUNC ####
        if USE_CUSTOM_MODEL:
            upscale_result = upscale_function(render_np, gaussians, viewpoint_cam, scale_factor, original_size, model)
            image = upscale_result["image"]
            residuals_map = upscale_result["residuals_map"]  # shape: [1,H,W]
            
            if show_depth_map:
                image = upscale_result["depth_map"]

            if show_residuals:
                # normalizzazione globale
                residuals_norm = residuals_map / (residuals_map.max() + 1e-8)
                
                # funzione esponenziale: enfatizza residui alti
                gamma = 3.0  # più alto gamma, più solo residui grandi diventano rossi
                residuals_scaled = residuals_norm ** gamma

                # crea maschera rossa
                red_mask = torch.zeros_like(image)
                red_mask[0:1, :, :] = residuals_scaled  # canale R

                # combinazione con immagine originale
                alpha = 0.7  # intensità della colorazione rossa
                image = (1 - alpha) * image + alpha * red_mask
        
        if show_depth_map and not USE_CUSTOM_MODEL:
            image = render_np["depth"]

        image = image.detach().cpu()

        if image.ndim == 3 and image.shape[0] == 3:
            image = image.permute(1,2,0).numpy()
            image = (image * 255).clip(0,255).astype('uint8')
            img = Image.fromarray(image, mode="RGB")

        elif image.ndim == 3 and image.shape[0] == 1:
            image = image[0].numpy()
            image = (image - image.min()) / (image.max() - image.min() + 1e-8)
            image = (image * 255).clip(0,255).astype('uint8')
            img = Image.fromarray(image, mode="L")

        frames.append(img)
    
    # Salva il video MP4 usando PIL
    frames[0].save(
        "output_saved/model.gif",
        save_all=True,
        append_images=frames[1:],
        duration=1000,
        loop=1
    )
    print(f"Video salvato")

def save_pixel_debug(custom_screenspace_points, image, sample_step=1):
    H, W = image.shape[-2:]
    
    points = custom_screenspace_points[::sample_step].cpu().detach()
    x = points[:,0].numpy()
    y = points[:,1].numpy()
    z = points[:,2].numpy()  # usa z per la tonalità

    print(custom_screenspace_points)
    print("pixel x range #####", np.nanmin(x), np.nanmax(x))
    print("pixel y range #####", np.nanmin(y), np.nanmax(y))
    print(np.sum(~np.isnan(x)))

    mask = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    x = x[mask]
    y = y[mask]
    z = z[mask]

    # normalizza z tra 0 e 1 per usarlo come intensità
    # normalizza z invertendo l’ordine
    z_norm = 1.0 - (z - np.nanmin(z)) / (np.nanmax(z) - np.nanmin(z) + 1e-8)
    colors = np.stack([z_norm, np.zeros_like(z_norm), np.zeros_like(z_norm)], axis=1)

    img_disp = image.cpu().permute(1,2,0).numpy()

    plt.figure(figsize=(10,10))
    plt.imshow(img_disp)
    plt.scatter(x, y, s=1, c=colors)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig("output_saved/debug.png", dpi=300)
    plt.close()

def visualize_gradient(render_pkg, tangent=False, sample_step=10, vector_scale=1.0):
    image = render_pkg["render"]  # [3,H,W]

    # [1,3,H,W]
    img = image.unsqueeze(0).float()

    # Luminanza
    luminance = (
        0.2126 * img[:, 0:1, ...] +
        0.7152 * img[:, 1:2, ...] +
        0.0722 * img[:, 2:3, ...]
    )  # [1,1,H,W]

    # Kernel Sobel
    kernel_dx = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=torch.float32, device=img.device).view(1,1,3,3)
    kernel_dy = torch.tensor([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=torch.float32, device=img.device).view(1,1,3,3)

    # Gradiente
    grad_x = F.conv2d(luminance, kernel_dx, padding=1)
    grad_y = F.conv2d(luminance, kernel_dy, padding=1)

    # Magnitudine
    grad_mag = torch.sqrt(grad_x**2 + grad_y**2)

    # --- PREPARAZIONE DATI CPU ---
    grad_mag_np = grad_mag.squeeze().detach().cpu().numpy()
    grad_mag_np = (grad_mag_np - grad_mag_np.min()) / (grad_mag_np.max() + 1e-8)

    gx = grad_x.squeeze().detach().cpu().numpy()
    gy = grad_y.squeeze().detach().cpu().numpy()

    H, W = grad_mag_np.shape

    # --- CAMPIONAMENTO ---
    ys = np.arange(0, H, sample_step)
    xs = np.arange(0, W, sample_step)
    X, Y = np.meshgrid(xs, ys)

    if not tangent:
        # gradiente
        U = gx[ys][:, xs]
        V = -gy[ys][:, xs]  # inversione asse Y per plotting
    else:
        # tangente
        U = -gy[ys][:, xs]
        V = -gx[ys][:, xs]  # inversione asse Y per plotting

    # Normalizzazione vettori (solo direzione)
    #norm = np.sqrt(U**2 + V**2) + 1e-8
    #U = U / norm
    #V = V / norm

    # --- PLOT ---
    plt.figure(figsize=(10,10))
    plt.imshow(grad_mag_np, cmap='gray')

    plt.quiver(
        X, Y, U, V,
        color='red',
        angles='xy',
        scale_units='xy',
        scale=vector_scale,
        width=0.002
    )

    plt.axis('off')
    plt.tight_layout()
    if not tangent:
        plt.savefig(f"output_saved/gradient_with_vectors.png", dpi=300)
    else:
        plt.savefig(f"output_saved/tangent_with_vectors.png", dpi=300)
    plt.close()

def generate_tangent_field(render_pkg, gaussians, camera, tangent=False, sample_step=10, vector_scale=1.0):
    viewspace_points = render_pkg["custom_viewspace_points"]
    image = render_pkg["render"]
    depth_map = render_pkg["depth"]
    H, W = image.shape[-2:]

    visibility_filter = render_pkg["visibility_filter"]
    indices = torch.where(visibility_filter)[0]
    if len(indices) == 0:
        print("Nessuna gaussiana visibile trovata per il plot.")
        return

    points_2d = viewspace_points[indices].detach().cpu()
    t_3d = gaussians._tangent[indices].detach().cpu()

    V = camera.world_view_transform.detach().cpu()
    t_view = (V[:3, :3] @ t_3d.T).T

    if not tangent:
        tx = t_view[:, 0]
        ty = -t_view[:, 1]
    else:
        tx = -t_view[:, 1]
        ty = -t_view[:, 0]
    t_xy = torch.stack([tx, ty], dim=1)

    pixels = torch.round(points_2d[:, :2]).long()
    pixels[:, 0] = torch.clamp(pixels[:, 0], 0, W - 1)
    pixels[:, 1] = torch.clamp(pixels[:, 1], 0, H - 1)

    # griglia
    grid_W = (W + sample_step - 1) // sample_step
    grid_H = (H + sample_step - 1) // sample_step

    cell_x = torch.div(pixels[:, 0], sample_step, rounding_mode='floor')
    cell_y = torch.div(pixels[:, 1], sample_step, rounding_mode='floor')

    # tensori accumulo
    t_sum = torch.zeros((grid_W, grid_H, 2))
    count = torch.zeros((grid_W, grid_H, 1))

    # accumulo
    for i in range(t_xy.shape[0]):
        cx = cell_x[i]
        cy = cell_y[i]
        t_sum[cx, cy] += t_xy[i]
        count[cx, cy] += 1

    # media
    t_mean = t_sum / (count + 1e-8)

    # flatten per plotting
    cx, cy = torch.meshgrid(torch.arange(grid_W), torch.arange(grid_H), indexing='ij')

    x = (cx * sample_step + sample_step // 2).reshape(-1).numpy()
    y = (cy * sample_step + sample_step // 2).reshape(-1).numpy()

    t_mean_flat = t_mean.reshape(-1, 2)

    # normalizzazione globale
    norms = torch.norm(t_mean_flat, dim=1, keepdim=True)
    max_norm = torch.max(norms)
    t_mean_flat = t_mean_flat / (max_norm + 1e-8)

    tx = t_mean_flat[:, 0].numpy()
    ty = t_mean_flat[:, 1].numpy()

    plt.figure(figsize=(10,10))
    img_disp = image.detach().cpu().permute(1,2,0).numpy()

    luminance = (
        0.2126 * img_disp[..., 0] +
        0.7152 * img_disp[..., 1] +
        0.0722 * img_disp[..., 2]
    )

    plt.imshow(luminance, cmap='gray')

    # --- DEPTH SU GRIGLIA ---
    depth = depth_map[0].detach().cpu()

    # accumulo depth per cella
    depth_sum = torch.zeros((grid_W, grid_H, 1))
    depth_count = torch.zeros((grid_W, grid_H, 1))

    for i in range(pixels.shape[0]):
        cx = cell_x[i]
        cy = cell_y[i]
        px = pixels[i, 0]
        py = pixels[i, 1]

        d = depth[py, px]  # attenzione: y prima di x
        depth_sum[cx, cy] += d
        depth_count[cx, cy] += 1

    depth_mean = depth_sum / (depth_count + 1e-8)

    # flatten
    depth_flat = depth_mean.reshape(-1)

    # normalizzazione [0,1]
    d_min = torch.min(depth_flat)
    d_max = torch.max(depth_flat)
    depth_norm = (depth_flat - d_min) / (d_max - d_min + 1e-8)

    # inverti: vicino = più luminoso
    depth_inv = 1.0 - depth_norm

    plt.quiver(
        x, y, tx, ty,
        depth_inv.numpy(),  # colore per vettore
        cmap='Reds',        # oppure 'viridis', 'plasma', ecc.
        angles='xy',
        scale_units='xy',
        width=0.002,
        scale=vector_scale
    )

    plt.axis('off')
    plt.tight_layout()
    if not tangent:
        plt.savefig("output_saved/gradient_bicycle.png", dpi=300)
    else:
        plt.savefig("output_saved/tangent_bicycle.png", dpi=300)
    plt.close()

def visualize_gradient_hr(render_pkg, gaussians, viewpoint_cam, scale_factor, tangent=False, sample_step=10, vector_scale=1.0):
    viewspace_points = render_pkg["custom_viewspace_points"]
    image = render_pkg["render"]
    depth_map = render_pkg["depth"]
    H, W = image.shape[-2:]

    visibility_filter = render_pkg["visibility_filter"]
    indices = torch.where(visibility_filter)[0]
    if len(indices) == 0:
        print("Nessuna gaussiana visibile trovata per il plot.")
        return

    points_2d = viewspace_points[indices].detach().cpu()
    t_3d = gaussians._tangent[indices].detach().cpu()

    V = viewpoint_cam.world_view_transform.detach().cpu()
    t_view = (V[:3, :3] @ t_3d.T).T

    if not tangent:
        tx = t_view[:, 0]
        ty = -t_view[:, 1]
    else:
        tx = -t_view[:, 1]
        ty = -t_view[:, 0]
    t_xy = torch.stack([tx, ty], dim=1)

    pixels = torch.round(points_2d[:, :2]).long()
    pixels[:, 0] = torch.clamp(pixels[:, 0], 0, W - 1)
    pixels[:, 1] = torch.clamp(pixels[:, 1], 0, H - 1)

    # griglia
    grid_W = (W + sample_step - 1) // sample_step
    grid_H = (H + sample_step - 1) // sample_step

    cell_x = torch.div(pixels[:, 0], sample_step, rounding_mode='floor')
    cell_y = torch.div(pixels[:, 1], sample_step, rounding_mode='floor')

    # tensori accumulo
    t_sum = torch.zeros((grid_W, grid_H, 2))
    count = torch.zeros((grid_W, grid_H, 1))

    # accumulo
    for i in range(t_xy.shape[0]):
        cx = cell_x[i]
        cy = cell_y[i]
        t_sum[cx, cy] += t_xy[i]
        count[cx, cy] += 1

    # media
    t_mean = t_sum / (count + 1e-8)

    # flatten per plotting
    cx, cy = torch.meshgrid(torch.arange(grid_W), torch.arange(grid_H), indexing='ij')

    x = (cx * sample_step + sample_step // 2).reshape(-1).numpy()
    y = (cy * sample_step + sample_step // 2).reshape(-1).numpy()

    t_mean_flat = t_mean.reshape(-1, 2)

    # normalizzazione globale
    norms = torch.norm(t_mean_flat, dim=1, keepdim=True)
    max_norm = torch.max(norms)
    t_mean_flat = t_mean_flat / (max_norm + 1e-8)

    tx = t_mean_flat[:, 0].numpy()
    ty = t_mean_flat[:, 1].numpy()

    plt.figure(figsize=(10,10))
    img_disp = viewpoint_cam.original_image.detach().cpu().permute(1,2,0).numpy()
    plt.imshow(img_disp)
    
    # --- espansione a risoluzione immagine ---
    t_dense = torch.zeros((H, W, 2))

    for i in range(H):
        for j in range(W):
            cx = j // sample_step
            cy = i // sample_step

            cx = min(cx, grid_W - 1)
            cy = min(cy, grid_H - 1)

            t_dense[i, j] = t_mean[cx, cy]

    # normalizzazione globale dei vettori
    norms = torch.norm(t_dense, dim=2, keepdim=True)
    t_dense = t_dense / (norms.max() + 1e-8)

    # estrazione componenti per quiver
    ys, xs = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')

    x = xs.reshape(-1).numpy()
    y = ys.reshape(-1).numpy()

    tx = t_dense[..., 0].reshape(-1).numpy()
    ty = t_dense[..., 1].reshape(-1).numpy()

    plt.quiver(
        x, y,
        tx, ty,
        color='red',
        angles='xy',
        scale_units='xy',
        scale=vector_scale,
        width=0.001
    )

    plt.axis('off')
    plt.tight_layout()
    if not tangent:
        plt.savefig("output_saved/gradient_hr.png", dpi=300)
    else:
        plt.savefig("output_saved/tangent_hr.png", dpi=300)
    plt.close()

### METRICHE ###
from skimage.metrics import structural_similarity as ssim_fn
import lpips

lpips_fn = lpips.LPIPS(net='vgg').cuda().eval()

def compute_metrics(image, gt):
    # image, gt: [3, H, W] in [0,1]

    mse = torch.mean((image - gt) ** 2)
    psnr = -10.0 * torch.log10(mse)

    # conversione per skimage: [H, W, C] e CPU numpy
    image_np = image.detach().cpu().permute(1, 2, 0).numpy()
    gt_np = gt.detach().cpu().permute(1, 2, 0).numpy()

    ssim_val = ssim_fn(image_np, gt_np, data_range=1.0, channel_axis=2)

    lpips_val = lpips_fn(image.unsqueeze(0), gt.unsqueeze(0)).item()

    return psnr.item(), ssim_val.item(), lpips_val

# usare questo per farlo fuznionare: python train.py -s data/bicycle/images_8 --eval
def evaluate_dataset(scene, render_func, pipe, background, USE_CUSTOM_MODEL):
    psnr_list = []
    ssim_list = []
    lpips_list = []

    # tipicamente scene.getTestCameras() nel repo 3DGS
    test_cameras = scene.getTestCameras()
    print(test_cameras)

    for cam in tqdm(test_cameras, desc="Evaluating"):
        render_pkg = render_func(cam, scene.gaussians, pipe, background, USE_CUSTOM_MODEL)
        image = render_pkg["render"]
        gt_image = cam.original_image.cuda()

        psnr, ssim, lpips_val = compute_metrics(image, gt_image)

        psnr_list.append(psnr)
        ssim_list.append(ssim)
        lpips_list.append(lpips_val)

    print("---- Evaluation Results ----")
    print(f"PSNR: {sum(psnr_list)/len(psnr_list):.4f}")
    print(f"SSIM: {sum(ssim_list)/len(ssim_list):.4f}")
    print(f"LPIPS: {sum(lpips_list)/len(lpips_list):.4f}")

def stats(obj):
    min_val = obj.min()
    max_val = obj.max()
    mean_val = obj.mean()
    var_val = obj.var()

    print(f"{str(obj)} stats - min:", min_val.item(),
        "max:", max_val.item(),
        "mean:", mean_val.item(),
        "var:", var_val.item())

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)

    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument('--disable_viewer', action='store_true', default=False)
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)

    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    # Start GUI server, configure and run training
    if not args.disable_viewer:
        network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations, args.checkpoint_iterations, args.start_checkpoint, args.debug_from)

    # All done
    print("\nTraining complete.")
