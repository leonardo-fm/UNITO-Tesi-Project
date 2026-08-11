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
from utils.loss_utils import l1_loss, ssim, create_window
from gaussian_renderer import render, network_gui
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
import io
import torch.nn.functional as F
from torchvision import transforms
import random
import math
import numpy as np
from cnn_models import cnn_model_v3 as cnn_model
from cnn_models import LIIF_model_v2 as liif_model
from cnn_models.learnable_downsampler import LearnableDownsampler
import matplotlib.pyplot as plt
import kornia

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
    #autoencoder = BicubicSR_AI().to(device)
    #optimizer_autoencoder = torch.optim.Adam(autoencoder.parameters(), lr=1e-4)
    #torch.autograd.set_detect_anomaly(True)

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
    ema_loss_for_log_cnn = 0.0
    ema_Ll1depth_for_log = 0.0
    ema_psnr_for_log_cnn = 0.0

    ################## COSE MIE ###################
    USE_CUSTOM_MODEL = True # PER SELEZIONARE SE FARE ADDESTRAMENTO NORMALE O MENO
    USE_CUSTOM_DENSIFY_AND_PRUNE = True
    scale_factor = 2 if USE_CUSTOM_MODEL else 1 # MODIFICARE QUI L'AUMENTO DI RENDERING
    original_size = viewpoint_stack[0].original_image.shape[-2:] # (H, W)
    image_index = 0 # 3 (frontale), 8 (alberi), 10 (case distanti)
    
    SIZE_PRUNE_FROM_ITER = 3000  # iterazione dopo cui il prune per dimensione e attivo
    SIZE_PRUNE_INTERVAL = 100    # ogni quante iterazioni potare per dimensione
    MAX_SCREEN_SIZE = 20         # size_threshold in screen space

    patch_start = 1
    patch_end = 1
    PATCH_ITERATIONS = 15000
    patch = 1 if USE_CUSTOM_MODEL else 1.0
    patch_size = (patch, patch)
    patch_offset = calculate_offsets_range_from_norm((0.0, 0.0), patch_size)
    
    # python train.py -s data/bicycle/images_8 --eval --opacity_reset_interval 31000
    #model = cnn_model.GaussianImplicitUpscaler(hidden_dim=64, upscale_factor=scale_factor, 
    #            final_size=original_size, scene_extent=scene.cameras_extent).cuda()
    model = liif_model.GaussianImplicitUpscaler(hidden_dim=64, mlp_depth=1, mlp_hidden=64, 
                upscale_factor=scale_factor, final_size=original_size, 
                scene_extent=scene.cameras_extent).cuda()
    #model.use_ve = False
    #model.use_pe = False
    #ITERATION_SWAP = 000
    RESOLUTION_RANGE=[scale_factor, scale_factor]
    RESOLUTION_MIN, RESOLUTION_MAX = min(RESOLUTION_RANGE), max(RESOLUTION_RANGE)
    RESOLUTION_VARIABLE = USE_CUSTOM_MODEL and RESOLUTION_MIN != RESOLUTION_MAX
    RESOLUTION_START = 15000
    #downsampler = LearnableDownsampler(scale=scale_factor, hidden=32, n_blocks=2).cuda()
    #model = cnn_model.GaussianImplicitUpscalerYCbCr(hidden_dim=128, final_size=original_size).cuda()
    optimizer_upscale = torch.optim.Adam(model.parameters(), lr=1e-4)
    #optimizer_downsampler = torch.optim.Adam(downsampler.parameters(), lr=1e-4)
    residual_threshold = 0 # 1 ci basiamo statisticamente solo sul residuo, 0 tutte
    depth_balance = 1 # 1 non contntiamo depth, 0 contiamo solo depth
    print(f"[PARAMETRI]\n|scale_factor={scale_factor}\n|residual_threshold={residual_threshold}\n|depth_balance={depth_balance}\n|patch_size={patch_size}")
    #torch.autograd.set_detect_anomaly(True)

    maker = GifMaker()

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
        #viewpoint_cam = viewpoint_stack[image_index]
        #vind = viewpoint_indices[image_index]
        # cercare TODO_CAMERA

        # Render
        if (iteration - 1) == debug_from:
            pipe.debug = True

        bg = torch.rand((3), device="cuda") if opt.random_background else background
        
        if USE_CUSTOM_MODEL:
            #iterations_norm = iteration / PATCH_ITERATIONS
            #patch_size_single = patch_end * iterations_norm + patch_start * (1 - iterations_norm)
            #patch_size_single = math.floor(patch_size_single * 10) / 10
            #current_ps = patch_size
            #patch_size = (patch_size_single, patch_size_single)
            
            if iteration < PATCH_ITERATIONS:
                patch_size = (patch_start, patch_start)
            else:
                patch_size = (patch_end, patch_end)
            #if current_ps != patch_size:
            #    print(patch_size)
            patch_offset = calculate_offsets_range_from_norm((random.random(), random.random()), patch_size)

        # Scala di rasterizzazione dell'iterazione
        current_scale_factor = scale_factor
        if RESOLUTION_VARIABLE and iteration > RESOLUTION_START:
            current_scale_factor = random.uniform(RESOLUTION_MIN, RESOLUTION_MAX)

        #### 3DGS ####
        render_pkg = render(viewpoint_cam, gaussians, pipe, bg, USE_CUSTOM_MODEL, use_trained_exp=dataset.train_test_exp,
                                separate_sh=SPARSE_ADAM_AVAILABLE, scale_factor=current_scale_factor, patch_size=patch_size, patch_offset=patch_offset)
        image, viewspace_point_tensor, visibility_filter, radii, depth_map = render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"], render_pkg["depth"]
        
        gt_full = viewpoint_cam.original_image.cuda()
        gt_image = crop_gt_image(gt_full, gt_full, patch_size, patch_offset)

        #upscale_result = upscale_function(render_pkg, gaussians, viewpoint_cam, scale_factor, original_size, model, iteration)
        #image_su = upscale_result["image"]

        if viewpoint_cam.alpha_mask is not None:
            alpha_mask = viewpoint_cam.alpha_mask.cuda()
            if USE_CUSTOM_MODEL:
                alpha_mask = downscale(alpha_mask, image.shape[-2:])
                #image = image * alpha_mask
                alpha_mask = crop_alpha_mask(alpha_mask, image, patch_size, patch_offset)
                image = image * alpha_mask
                #image = upscale_bicubical(image, original_size, ignore=True)
            else:
                image = image * alpha_mask

        # Loss
        lr_image = image
        lr_target = gt_image

        if USE_CUSTOM_MODEL:
            #gt_image = crop_gt_image(gt_image, image, patch_size, patch_offset)
            #gt_image = upscale_bicubical(gt_image, original_size, ignore=True)
            lr_target = downscale(gt_image, image.shape[-2:])
            # Downsampler
            #Ht, Wt = image.shape[-2:]
            #gt_crop = gt_image[:, :Ht * scale_factor, :Wt * scale_factor]
            #lr_target = downsampler(gt_crop.unsqueeze(0)).squeeze(0)

        Ll1 = l1_loss(lr_image, lr_target)

        if FUSED_SSIM_AVAILABLE:
            ssim_value = fused_ssim(lr_image.unsqueeze(0), lr_target.unsqueeze(0))
        else:
            ssim_value = ssim(lr_image, lr_target)

        # Loss function
        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_value)
   
        # Depth regularization
        Ll1depth_pure = 0.0
        if depth_l1_weight(iteration) > 0 and viewpoint_cam.depth_reliable:
            invDepth = render_pkg["depth"]
            mono_invdepth = viewpoint_cam.invdepthmap.cuda()
            depth_mask = viewpoint_cam.depth_mask.cuda()

            Ll1depth_pure = torch.abs((invDepth - mono_invdepth) * depth_mask).mean()
            Ll1depth = depth_l1_weight(iteration) * Ll1depth_pure 
            loss += Ll1depth
            Ll1depth = Ll1depth.item()
        else:
            Ll1depth = 0

        loss.backward()
        ##############

        image_su = None

        upscale_result = bicubic_upscale_with_gt(render_pkg, viewpoint_cam, current_scale_factor)
        image_su = upscale_result["image"]

        #### UPSCALE FUNC ####
        if USE_CUSTOM_MODEL:# and iteration > ITERATION_SWAP:
            #maker.process_image(image)
            #if iteration <= ITERATION_SWAP:
            #    lr_input = downscale(gt_image, image.shape[-2:]).unsqueeze(0)
            #    image_su = model(lr_input)["image"].squeeze(0)
            #    #image_su = model_forward(model, lr_input)["image"].squeeze(0)
            #    #image_su = model_forward(model, lr_input, viewpoint_cam)["image"].squeeze(0)
            #else:
            render_pkg_detached = {k: (v.detach() if isinstance(v, torch.Tensor) else v) for k, v in render_pkg.items()}
            upscale_result = upscale_function(render_pkg_detached, gaussians, viewpoint_cam, current_scale_factor, original_size, model, iteration)
            image_su = upscale_result["image"]
            
            #if iteration % 1000 == 0:
            #    save_image(residual_map, "_res")
            #    save_image(image_su, "_su")
        
            # --- OTTIMIZZAZIONE UPSCALER (COMPOSITA CON GUIDA GEOMETRICA) ---
            # Bilanciamento dei pesi per guidare l'estrazione delle alte frequenze
            lambda_sobel = 0 # 0.1
            lambda_freq = 0 # 0.005
            lambda_spatial = 1 # 0.005
        
            # 1. Calcolo MSE pesato spazialmente
            loss_sr = F.l1_loss(image_su, gt_image)
            # residuo per la densify: deficit di contrasto locale — alto solo dove la GT
            # ha texture e il render no; i bordi netti disallineati (che la 1-SSIM premiava
            # troppo) non generano domanda. detach + no_grad: solo per la densify, niente grafo.
            with torch.no_grad():
                residual_map = contrast_deficit_map(image_su.detach(), gt_image)   # [1,H,W]
        
            #image_su_batched = image_su.unsqueeze(0)
            #gt_image_batched = gt_image.unsqueeze(0)
            #loss_ssim_sr = kornia.losses.ssim_loss(image_su_batched, gt_image_batched, window_size=11, max_val=1.0, reduction='mean')
            #
            #alpha = 0.25
            #loss_sr = (alpha * loss_mse_sr) + ((1.0 - alpha) * loss_ssim_sr)
        
            # 2. Calcolo Sobel Loss pesata spazialmente
            #loss_sobel = sobel_loss(image_su, gt_image)
        
            # 3. Frequency Loss (rimane globale poiché opera nel dominio delle frequenze)
            #loss_ft = frequency_loss_hamming(image_su, gt_image)
            #loss_ft = depth_weighted_frequency_loss(image_su, gt_image, depth_map, alpha=4.0)
        
            #loss_spatial = get_spatial_high_freq_loss_pct(image_su, gt_image, percentage=20)#, save_img=(iteration % 1000 == 0))
        
            # Loss totale combinata
            #loss_total_upscale = loss_sr + (lambda_sobel * loss_sobel) + (lambda_freq * loss_ft) + (lambda_spatial * loss_spatial)
            lambda_loss = 1 
            loss_total_upscale = (loss_sr * lambda_loss)# + (loss_spatial * (1 - lambda_loss))
        
            optimizer_upscale.zero_grad()
            loss_total_upscale.backward()
            optimizer_upscale.step()
            
            ema_loss_for_log_cnn = 0.4 * loss_sr.item() + 0.6 * ema_loss_for_log_cnn
            #ema_Ll1depth_for_log = 0.4 * Ll1depth + 0.6 * ema_Ll1depth_for_log
            ema_psnr_for_log_cnn = 10 * torch.log10(1**2 / F.mse_loss(image_su, gt_image))
        ######################

        ##### DOWNSAMPLER - UPSCALE ####
        #if USE_CUSTOM_MODEL and iteration % 10 == 0:
        #    hr_from_lr = model(gt_image.unsqueeze(0))["image"].squeeze(0)
        #
        #    loss_sr = F.l1_loss(hr_from_lr, gt_image)
        #    loss_spatial = get_spatial_high_freq_loss_pct(hr_from_lr, gt_image, percentage=20)
        #    lambda_loss = 0.75
        #    loss_total_up_down = (loss_sr * lambda_loss) + (loss_spatial * (1 - lambda_loss))
        #
        #    optimizer_downsampler.zero_grad()
        #    loss_total_up_down.backward()
        #    optimizer_downsampler.step()
        ################################

        iter_end.record()

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            #ema_Ll1depth_for_log = 0.4 * Ll1depth + 0.6 * ema_Ll1depth_for_log
            ema_psnr_for_log = 10 * torch.log10(1**2 / F.mse_loss(lr_image, lr_target))

            if iteration % 10 == 0:
                if USE_CUSTOM_MODEL:
                    postfix_dict = {
                        "L": f"{ema_loss_for_log:.3f}",
                        "L_C": f"{ema_loss_for_log_cnn:.3f}",
                        #"Depth Loss": f"{ema_Ll1depth_for_log:.7f}",
                        "PSNR": f"{ema_psnr_for_log:.2f}",
                        "PSNR_C": f"{ema_psnr_for_log_cnn:.2f}",
                        "NG": f"{gaussians.get_xyz.shape[0]}"
                    }
                else:
                    postfix_dict = {
                        "Loss": f"{ema_loss_for_log:.3f}",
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
            #    evaluate_single_camera(scene, image_index, render, pipe, bg, USE_CUSTOM_MODEL)
            #    save_image(sr_image)
            #    save_image(gt_image, "_gt")
            #    generate_rotation_video(gaussians, scene, pipe, bg, original_size, model, USE_CUSTOM_MODEL, scale_factor=scale_factor, show_residuals=False, show_depth_map=False)
            #    visualize_gradient(render_pkg, tangent=True, sample_step=2, vector_scale=0.4)
            #    generate_tangent_field(render_pkg, gaussians, viewpoint_cam, tangent=False, sample_step=2, vector_scale=0.2)
            #    save_pixel_debug(render_pkg["custom_viewspace_points"], render_pkg["render"])
            #    evaluate_dataset(scene, render, pipe, bg, model, USE_CUSTOM_MODEL, scale_factor, original_size)
            #    visualize_gradient_hr(render_pkg, gaussians, viewpoint_cam, scale_factor, tangent=True, sample_step=10, vector_scale=1.0)
            #    sys.exit(0)

            # Log and save
            # si rompe per via del pezzo in più di tangent
            #training_report(tb_writer, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, render, (pipe, background, 1., SPARSE_ADAM_AVAILABLE, None, dataset.train_test_exp), dataset.train_test_exp)
            if (iteration in saving_iterations):
            #if iteration == 10000:

                gt_image = viewpoint_cam.original_image.cuda()
                save_image(gt_image, "_gt")
                
                if USE_CUSTOM_MODEL:
                    sr_image = image_su
                    save_image(sr_image)
                    save_depth(depth_map)
                else:
                    save_image(lr_image)
                    save_depth(render_pkg["depth"])
                
                #print("\n[ITER {}] Saving Gaussians".format(iteration))
                print("\n#====# Training arrived at {} iterations #====#".format(iteration))
                #scene.save(iteration)
                #maker.process_image(image, save=True, filename="output_saved/3dgs_lr.gif")
                evaluate_dataset(scene, render, pipe, bg, model, USE_CUSTOM_MODEL, scale_factor, original_size, elapsed=progress_bar.format_dict['elapsed'])
                #evaluate_dataset_on_gt(scene, render, pipe, bg, model, USE_CUSTOM_MODEL, scale_factor, original_size)
                #evaluate_single_camera(sr_image, gt_image) # TODO_CAMERA
                ######################## SALVIAMO ANCHE IL VIDEO QUI ########################
                #if USE_CUSTOM_MODEL:
                #    #generate_tangent_field(render_pkg, gaussians, viewpoint_cam, tangent=False, sample_step=2, vector_scale=0.2)
                #    #generate_rotation_video(gaussians, scene, pipe, bg, original_size, model, USE_CUSTOM_MODEL, scale_factor=scale_factor, show_residuals=False, show_depth_map=False)
                #    for s in [1.0, 0.5, 0.35, 0.25, 0.1]:
                #        evaluate_multiscale(s, model, scene, render, pipe, bg)
                #sys.exit(0)

            # Densification
            if iteration < opt.densify_until_iter:                    
                # Keep track of max radii in image-space for pruning
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter, patch_size)
                if USE_CUSTOM_MODEL and USE_CUSTOM_DENSIFY_AND_PRUNE:# and iteration > ITERATION_SWAP:
                    # accumulo multi-vista del residuo CNN, simmetrico ad add_densification_stats
                    gr = compute_gaussian_residual(residual_map, render_pkg, gaussians, depth_balance=depth_balance)
                    gaussians.add_densification_cnn_stats(gr[:, 3], visibility_filter)
                reset_opacity = iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    #size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    size_threshold = MAX_SCREEN_SIZE if (iteration > SIZE_PRUNE_FROM_ITER and iteration % SIZE_PRUNE_INTERVAL == 0) else None
                    gaussians_residual = None
                    if USE_CUSTOM_MODEL and USE_CUSTOM_DENSIFY_AND_PRUNE:# and iteration > ITERATION_SWAP:
                        gaussians_residual = compute_densify_verdict(gaussians, opt.densify_grad_threshold)

                    extent = scene.cameras_extent
                    if USE_CUSTOM_MODEL:
                        extent = scene.cameras_extent / patch_size[0] # per patch
                    
                    #if iteration <= ITERATION_SWAP:
                    #    gaussians.densify_and_prune(opt.densify_grad_threshold, 0.005, extent, size_threshold,
                    #                                radii, gaussians_residual, residual_threshold, False)
                    #else:
                    #    # AND: gradiente 3DGS accumulato & residuo CNN accumulato (rimappato)
                    gaussians.densify_and_prune(opt.densify_grad_threshold, 0.005, extent, size_threshold,
                                                    radii, gaussians_residual, residual_threshold, 
                                                    (USE_CUSTOM_MODEL and USE_CUSTOM_DENSIFY_AND_PRUNE))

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

### PATCH ###
def calculate_offsets_range_from_norm(norm, patch_size):
    nx, ny = norm
    su, sv = patch_size
    offset_u = nx * (1.0 - su)
    offset_v = ny * (1.0 - sv)
    return (offset_u, offset_v)

def crop_gt_image(gt_image, reference_image, patch_size, patch_offset):
    # Estrazione dei valori dalle tuple
    su, sv = patch_size
    u0, v0 = patch_offset
    
    C, H, W = gt_image.shape
    
    # 1. Calcolo delle coordinate in pixel sulla GT originale
    # Usiamo round() per essere consistenti con il calcolo dei pixel del rasterizzatore
    left = int(round(u0 * W))
    top = int(round(v0 * H))
    width = int(round(su * W))
    height = int(round(sv * H))
    
    # 2. Ritaglio (Slicing)
    # PyTorch usa la convenzione [Canali, Altezza (y), Larghezza (x)]
    gt_patch = gt_image[:, top:top+height, left:left+width]
    
    # allineaiamo 
    gt_patch = F.interpolate(
            gt_patch.unsqueeze(0), 
            size=reference_image.shape[-2:], 
            mode='bilinear', 
            align_corners=False
        ).squeeze(0)

    return gt_patch

def crop_alpha_mask(alpha_mask, reference_image, patch_size, patch_offset):
    if alpha_mask is None:
        return None

    # Assicuriamoci che sia [C, H, W], solitamente C=1 per le maschere
    if len(alpha_mask.shape) == 2:
        alpha_mask = alpha_mask.unsqueeze(0)
    
    C, H, W = alpha_mask.shape
    su, sv = patch_size
    u0, v0 = patch_offset

    # 1. Calcolo coordinate di ritaglio sulla risoluzione della maschera
    left = int(round(u0 * W))
    top = int(round(v0 * H))
    w_crop = int(round(su * W))
    h_crop = int(round(sv * H))

    # 2. Esegui il crop
    mask_patch = alpha_mask[:, top:top+h_crop, left:left+w_crop]
    
    # allineaiamo 
    mask_patch = F.interpolate(
            mask_patch.unsqueeze(0), 
            size=reference_image.shape[-2:], 
            mode='bilinear', 
            align_corners=False
        ).squeeze(0)

    return mask_patch

def upscale_bicubical(image, original_size, ignore=False):
    if ignore:
        return image

    # F.interpolate richiede un batch [B, C, H, W]
    # Aggiungiamo la dimensione batch con unsqueeze(0)
    if len(image.shape) == 3:
        image = image.unsqueeze(0)
        
    # Eseguiamo l'upscale
    # mode='bicubic' è più lento ma produce bordi più morbidi e dettagliati di 'bilinear'
    # align_corners=False è lo standard per evitare shift nei pixel
    upscaled = F.interpolate(
        image, 
        size=original_size, 
        mode='bicubic', 
        align_corners=False
    )
    
    # Rimuoviamo la dimensione batch e torniamo a [C, H, W]
    return upscaled.squeeze(0).clamp(0, 1) # clamp per evitare artefatti fuori range [0,1]

def downscale(image, original_size):
    # F.interpolate richiede un batch [B, C, H, W]
    # Aggiungiamo la dimensione batch con unsqueeze(0)
    if len(image.shape) == 3:
        image = image.unsqueeze(0)
        
    # Eseguiamo l'upscale
    # mode='bicubic' è più lento ma produce bordi più morbidi e dettagliati di 'bilinear'
    # align_corners=False è lo standard per evitare shift nei pixel
    upscaled = F.interpolate(image, size=original_size, mode='area')
    
    # Rimuoviamo la dimensione batch e torniamo a [C, H, W]
    return upscaled.squeeze(0).clamp(0, 1) # clamp per evitare artefatti fuori range [0,1]

### UPSCALE ###
def upscale_function(render_pkg, gaussians, camera, scale_factor, original_size, model, iteration=0):
    ##### UPSCALE #####
    #if iteration < 4000:
    #else:
    
    if camera.alpha_mask is not None:
        alpha_mask = camera.alpha_mask.cuda()
        alpha_mask = downscale(alpha_mask, render_pkg["render"].shape[-2:])
        render_pkg["render"] = render_pkg["render"] * alpha_mask

    result = cnn_upscale(render_pkg, model, camera)
    #result = bicubic_upscale_with_gt(render_pkg, camera, scale_factor)
    #result = tangent_upscale(render_pkg, gaussians, camera, scale_factor, original_size)

    #result["image"] = upscale_bicubical(result["image"], original_size)
    result["depth_map"] = upscale_bicubical(render_pkg["depth"], original_size)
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
    residual_map = (image_hr - image_gt).abs()

    # riduzione canali a mappa scalare
    residual_map = residual_map.mean(0, keepdim=True)

    return {"image": image_hr, "residual_map": residual_map, "depth_map": depth_hr}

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
    residual_map = (gx_sample * dx.unsqueeze(0) + gy_sample * dy.unsqueeze(0)).abs()
    
    # normalization
    min_val = residual_map.min()
    max_val = residual_map.max()

    residual_map = (residual_map - min_val) / (max_val - min_val + 1e-8)

    return {"image": image_hr, "residual_map": residual_map}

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
    residual_map = torch.zeros((Hh,Wh), device=device)
    weight_map = torch.zeros((Hh,Wh), device=device)

    # scatter_add contributi
    image_hr.index_put_((channel_idx, ys_flat_repeat, xs_flat_repeat),
                        contrib_flat.flatten() * weight_flat.repeat(C), accumulate=True)
    residual_map.index_put_((ys_flat_repeat[:N*K], xs_flat_repeat[:N*K]),
                             (tangent_flat * weight_flat).repeat(1), accumulate=True)
    weight_map.index_put_((ys_flat, xs_flat), weight_flat, accumulate=True)

    # normalizzazione
    mask = weight_map > 0
    for c in range(C):
        image_hr[c, mask] /= weight_map[mask]
    residual_map[mask] /= weight_map[mask]

    return {"image": image_hr, "residual_map": residual_map}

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

# View encoding (v3_VE): i raggi per-pixel di una camera sono costanti, quindi
# si calcolano una volta sola e si riusano. Chiave: (uid camera, H, W).
_view_dirs_cache = {}

def model_forward(model, x_lr, camera=None):
    """Forward del modello CNN, con view encoding se il modello lo supporta.

    Con cnn_model_v3_VE e una camera disponibile passa i raggi per-pixel
    (camera->pixel, coordinate mondo) come `view_dirs`; con gli altri modelli
    (o senza camera) e' il forward liscio: nessun cambiamento di comportamento.
    """
    if camera is not None and hasattr(model, "compute_view_dirs"):
        H, W = x_lr.shape[-2:]
        key = (camera.uid, H, W)
        if key not in _view_dirs_cache:
            _view_dirs_cache[key] = model.compute_view_dirs(camera, H, W, device=x_lr.device)
        return model(x_lr, view_dirs=_view_dirs_cache[key])
    return model(x_lr)

def cnn_upscale(render_pkg, model, camera=None):
    image = render_pkg["render"].unsqueeze(0)
    #depth = render_pkg["depth"].unsqueeze(0)
    
    # normalizzazione depth
    #depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
    
    # caloliamo la mappa per il gradiente del colore
    # color_grad = compute_color_gradient(image)
    #image = torch.cat([image, depth], dim=1)
    
    #result_cnn = model_forward(model, image)
    #result_cnn = model_forward(model, image, camera)
    result_cnn = model(image)
    #result_cnn = model(image, invdepth=render_pkg["depth"], camera=camera)
    image = result_cnn["image"].squeeze(0)
    residual_map = result_cnn["residual_map"].squeeze(0)

    return {"image": image, "depth_map": None, "residual_map": residual_map}

def EDSR_upscale(render_pkg, model):
    image = render_pkg["render"].unsqueeze(0)

    image = image * 255.0
    result = model(image)
    result = result / 255.0

    image = result.squeeze(0)
    residual_map = None

    return {"image": image, "residual_map": residual_map}

def compute_gaussian_residual(residual_map, render_out, gaussians, depth_balance=0.5):
    device = residual_map.device
    H_hr, W_hr = residual_map.shape[1:]
    H_lr, W_lr = render_out["depth"].shape[1:]

    # ridimensionamento residui HR -> LR mantenendo batch
    residuals_lr = F.interpolate(residual_map.unsqueeze(0), size=(H_lr, W_lr), mode="bilinear", align_corners=False).squeeze(0)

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

def get_image_gradients(img):
    """
    Calcola i gradienti orizzontali e verticali di un'immagine.
    img: [C, H, W] o [B, C, H, W]
    """
    # Differenza tra pixel vicini in orizzontale
    grad_x = img[..., :, 1:] - img[..., :, :-1]
    # Differenza tra pixel vicini in verticale
    grad_y = img[..., 1:, :] - img[..., :-1, :]
    return grad_x, grad_y

def sobel_loss_old(sr, gt):
    # Kernel di Sobel
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3).cuda()
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3).cuda()
    
    def apply_sobel(img):
        # Forza l'immagine a 4D [B, C, H, W]
        if img.dim() == 3: img = img.unsqueeze(0)
        B, C, H, W = img.shape
        
        # Applichiamo il filtro a ogni canale separatamente
        # Usiamo groups=C per processare tutti i canali in un colpo solo (più veloce)
        # Ma per semplicità ora facciamo un loop sui canali se C > 1
        grads = []
        for i in range(C):
            ch = img[:, i:i+1, :, :]
            gx = F.conv2d(ch, sobel_x, padding=1)
            gy = F.conv2d(ch, sobel_y, padding=1)
            grads.append(torch.sqrt(gx**2 + gy**2 + 1e-8))
        return torch.cat(grads, dim=1)

    map_sr = apply_sobel(sr)
    map_gt = apply_sobel(gt)
    
    return F.l1_loss(map_sr, map_gt)

### LOSS NEW ###
def sobel_loss(img_pred, img_gt, reduction='mean'):
    device = img_pred.device  # Dinamico per evitare hardcoding "cuda"
    
    # Gestione delle dimensioni per garantire il formato batch a 4D
    if len(img_pred.shape) == 3:
        img_pred = img_pred.unsqueeze(0)
    if len(img_gt.shape) == 3:
        img_gt = img_gt.unsqueeze(0)
        
    B, C, H, W = img_pred.shape
    
    # Definizione dei nuclei di Sobel per le direzioni X e Y
    kernel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3)
    kernel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3)
    
    # Espansione dei nuclei per elaborare i canali indipendentemente (convoluzione depthwise)
    kernel_x = kernel_x.repeat(C, 1, 1, 1)
    kernel_y = kernel_y.repeat(C, 1, 1, 1)
    
    # Calcolo dei gradienti per l'immagine predetta
    grad_x_pred = F.conv2d(img_pred, kernel_x, padding=1, groups=C)
    grad_y_pred = F.conv2d(img_pred, kernel_y, padding=1, groups=C)
    magnitude_pred = torch.sqrt(grad_x_pred**2 + grad_y_pred**2 + 1e-8)
    
    # Calcolo dei gradienti per l'immagine Ground Truth
    grad_x_gt = F.conv2d(img_gt, kernel_x, padding=1, groups=C)
    grad_y_gt = F.conv2d(img_gt, kernel_y, padding=1, groups=C)
    magnitude_gt = torch.sqrt(grad_x_gt**2 + grad_y_gt**2 + 1e-8)
    
    # Calcolo dell'errore assoluto tra le mappe dei gradienti
    loss_map = torch.abs(magnitude_pred - magnitude_gt)
    
    # Gestione della riduzione in base al parametro passato
    if reduction == 'none':
        return loss_map
    elif reduction == 'mean':
        return loss_map.mean()
    elif reduction == 'sum':
        return loss_map.sum()
    else:
        raise ValueError(f"Reduction {reduction} non supportata.")

def frequency_loss(img_pred, img_gt):
    # Calcolo della trasformata di Fourier reale in 2D
    fft_pred = torch.fft.rfft2(img_pred, dim=(-2, -1))
    fft_gt = torch.fft.rfft2(img_gt, dim=(-2, -1))
    
    # Estrazione delle ampiezze dello spettro frequenziale
    amp_pred = torch.abs(fft_pred)
    amp_gt = torch.abs(fft_gt)
    
    # Loss basata sulla differenza dello spettro (alte frequenze)
    return F.l1_loss(amp_pred, amp_gt)

def frequency_loss_hamming(img_pred, img_gt):
    device = img_pred.device
    
    if len(img_pred.shape) == 3:
        img_pred = img_pred.unsqueeze(0)
    if len(img_gt.shape) == 3:
        img_gt = img_gt.unsqueeze(0)
        
    B, C, H, W = img_pred.shape
    
    # Generazione dei vettori di Hamming monodimensionali
    win_h = torch.hamming_window(H, periodic=False, device=device)
    win_w = torch.hamming_window(W, periodic=False, device=device)
    
    # Creazione della finestra bidimensionale tramite prodotto esterno
    window_2d = torch.outer(win_h, win_w) # Forma: [H, W]
    
    # Espansione della finestra per il broadcasting con il tensore [B, C, H, W]
    window_2d = window_2d.unsqueeze(0).unsqueeze(0)
    
    # Applicazione della finestra di Hamming prima della trasformata
    img_pred_windowed = img_pred * window_2d
    img_gt_windowed = img_gt * window_2d
    
    # Trasformata di Fourier reale in 2D
    fft_pred = torch.fft.rfft2(img_pred_windowed, dim=(-2, -1))
    fft_gt = torch.fft.rfft2(img_gt_windowed, dim=(-2, -1))
    
    # Estrazione delle ampiezze dello spettro
    amp_pred = torch.abs(fft_pred)
    amp_gt = torch.abs(fft_gt)
    
    return F.l1_loss(amp_pred, amp_gt)

def depth_weighted_frequency_loss(img_pred, img_gt, depth_map, alpha=2.0):
    device = img_pred.device
    
    if len(img_pred.shape) == 3:
        img_pred = img_pred.unsqueeze(0)
    if len(img_gt.shape) == 3:
        img_gt = img_gt.unsqueeze(0)
    if len(depth_map.shape) == 3:
        depth_map = depth_map.unsqueeze(0)
        
    B, C, H, W = img_pred.shape
    
    # 1. Normalizzazione della Depth Map tra 0 (vicino) e 1 (lontano) per ogni batch
    d_min = depth_map.view(B, -1).min(dim=1)[0].view(B, 1, 1, 1)
    d_max = depth_map.view(B, -1).max(dim=1)[0].view(B, 1, 1, 1)
    norm_depth = (depth_map - d_min) / (d_max - d_min + 1e-8)
    
    # 2. Creazione della mappa di peso (esponenziale per dare più enfasi allo sfondo)
    # Peso = 1.0 in primo piano, aumenta muovendosi verso lo sfondo
    weight_map = 1.0 + torch.pow(norm_depth, alpha)
    
    # 3. Generazione e applicazione della finestra di Hamming (rimozione artefatti di bordo)
    win_h = torch.hamming_window(H, periodic=False, device=device)
    win_w = torch.hamming_window(W, periodic=False, device=device)
    window_2d = torch.outer(win_h, win_w).unsqueeze(0).unsqueeze(0) # [1, 1, H, W]
    
    # 4. Modulazione spaziale: Applichiamo sia Hamming che il peso della profondità
    # Il peso viene applicato direttamente sulle immagini prima della FFT
    img_pred_weighted = img_pred * window_2d * weight_map
    img_gt_weighted = img_gt * window_2d * weight_map
    
    # 5. Trasformata di Fourier reale in 2D
    fft_pred = torch.fft.rfft2(img_pred_weighted, dim=(-2, -1))
    fft_gt = torch.fft.rfft2(img_gt_weighted, dim=(-2, -1))
    
    # 6. Estrazione delle ampiezze e calcolo della loss L1
    amp_pred = torch.abs(fft_pred)
    amp_gt = torch.abs(fft_gt)
    
    return F.l1_loss(amp_pred, amp_gt)

def get_spatial_high_freq_loss_pct(image_su, gt_image, percentage=50, save_img=False, return_map=False):
    if image_su.dim() == 3:
        image_su = image_su.unsqueeze(0)
        gt_image = gt_image.unsqueeze(0)
        
    # 1. Trasformata di Fourier 2D e shift al centro
    fft_su = torch.fft.fftshift(torch.fft.fft2(image_su, dim=(-2, -1)), dim=(-2, -1))
    fft_gt = torch.fft.fftshift(torch.fft.fft2(gt_image, dim=(-2, -1)), dim=(-2, -1))
    
    B, C, H, W = fft_su.shape
    
    # 2. Calcolo del raggio massimo possibile (distanza dal centro al bordo più vicino)
    # Usiamo il lato minore per garantire che il cerchio rimanga dentro lo spettro
    max_radius = min(H, W) // 2
    
    # 3. Conversione della percentuale in raggio effettivo di pixel
    # Se inserisci 50, prenderà il 50% del raggio massimo
    radius = int(max_radius * (percentage / 100.0))
    
    # 4. Creazione della maschera passa-alto circolare
    Y, X = torch.meshgrid(torch.arange(H, device=image_su.device), torch.arange(W, device=image_su.device), indexing='ij')
    dist = torch.sqrt((X - W//2)**2 + (Y - H//2)**2)
    high_pass_mask = (dist > radius).float().unsqueeze(0).unsqueeze(0)
    
    # 5. Applicazione della maschera
    high_fft_su = fft_su * high_pass_mask
    high_fft_gt = fft_gt * high_pass_mask
    
    # 6. Trasformata Inversa per ritornare ai pixel
    high_fft_su_ishift = torch.fft.ifftshift(high_fft_su, dim=(-2, -1))
    high_fft_gt_ishift = torch.fft.ifftshift(high_fft_gt, dim=(-2, -1))
    
    high_freq_img_su = torch.fft.ifft2(high_fft_su_ishift, dim=(-2, -1)).real
    high_freq_img_gt = torch.fft.ifft2(high_fft_gt_ishift, dim=(-2, -1)).real

    if save_img:
        save_image(high_freq_img_gt, "_space_gt")
        save_image(high_freq_img_su, "_space_su")
    
    # 7. Calcolo della loss
    if return_map:
        # mappa per-pixel del residuo ad alta frequenza, [1,H,W] come la residual_map L1
        return (high_freq_img_su - high_freq_img_gt).abs().mean(dim=1).squeeze(0).unsqueeze(0)
    #return F.l1_loss(high_freq_img_su, high_freq_img_gt)
    return F.mse_loss(high_freq_img_su, high_freq_img_gt)

def contrast_deficit_map(image_su, gt_image, window_size=11, eps=0.01):
    """Deficit di contrasto locale: alto dove la GT ha texture e il render no.

    deficit = clamp(sigma_gt - sigma_su, min=0) / (sigma_gt + eps)
    - blob piatto su texture GT -> ~1 (massima priorita' di densify)
    - bordo netto disallineato (sigma simili) -> ~0 (non ruba budget)
    - GT liscia -> ~0; render piu' contrastato della GT -> 0 (clamp)
    eps smorza le zone quasi-lisce: contrasti GT sotto ~eps non generano domanda.
    """
    if image_su.dim() == 3:
        image_su = image_su.unsqueeze(0)
        gt_image = gt_image.unsqueeze(0)
    channel = image_su.size(1)
    window = create_window(window_size, channel).to(device=image_su.device, dtype=image_su.dtype)
    pad = window_size // 2
    mu1 = F.conv2d(image_su, window, padding=pad, groups=channel)
    mu2 = F.conv2d(gt_image, window, padding=pad, groups=channel)
    sigma_su = (F.conv2d(image_su * image_su, window, padding=pad, groups=channel) - mu1 * mu1).clamp(min=0).sqrt()
    sigma_gt = (F.conv2d(gt_image * gt_image, window, padding=pad, groups=channel) - mu2 * mu2).clamp(min=0).sqrt()
    deficit = (sigma_gt - sigma_su).clamp(min=0) / (sigma_gt + eps)
    return deficit.mean(1)  # [1,H,W]

def compute_densify_verdict(gaussians, grad_threshold):
    """Fusione dei segnali di densificazione: gradiente 3DGS necessario,
    deficit di contrasto e footprint come confermatori in OR.

    - voto 1, gradiente 3DGS accumulato: unica soglia ASSOLUTA (auto-limitante:
      a scena convergente smette di selezionare -> niente esplosione).
    - voto 2, deficit di contrasto accumulato multi-vista (residual_accum/denom_cnn):
      texture GT persa dal render+CNN; candidate solo le viste nella finestra.
    - voto 3, footprint screen-space (max_radii2D, gia' accumulato per finestra):
      splat giganti = zona trascurata; cieco al contrasto.
    I confermatori sono sogliati al quantile 1-frac del proprio segnale, dove frac
    e' la selettivita' del criterio 3DGS -> stessa severita' individuale.
    NB: il 2-su-3 puro esplode a downscale alti (la coppia deficit+footprint e'
    tutta a quantile, relativa, e si autoconferma per sempre).

    Ritorna il tensore [N,4] atteso da densify_and_clone/split: colonna 3 =
    grad_threshold*2 se la gaussiana e' selezionata, 0 altrimenti.
    """
    res = torch.nan_to_num(gaussians.residual_accum / gaussians.denom_cnn).view(-1)
    g = torch.nan_to_num((gaussians.xyz_gradient_accum / gaussians.denom).norm(dim=-1))

    frac = (g >= grad_threshold).float().mean().clamp(min=1e-6, max=1.0)
    q = (1.0 - frac).clamp(0.0, 1.0).item()

    vote_grad = g >= grad_threshold

    seen = gaussians.denom_cnn.view(-1) > 0
    res_seen = res[seen]
    vote_res = seen & (res >= torch.quantile(res_seen, q)) if res_seen.numel() > 0 else torch.zeros_like(seen)

    f = gaussians.max_radii2D.float().view(-1)
    on_screen = f > 0
    f_seen = f[on_screen]
    vote_foot = on_screen & (f >= torch.quantile(f_seen, q)) if f_seen.numel() > 0 else torch.zeros_like(on_screen)

    selected = vote_grad & (vote_res | vote_foot)

    verdict = torch.zeros((g.shape[0], 4), device=g.device)
    verdict[:, 3] = torch.where(selected, grad_threshold * 2.0, torch.zeros_like(g))
    #print(f"[DENSIFY] frac {frac:.4f}  grad {int(vote_grad.sum())}  res {int(vote_res.sum())}  foot {int(vote_foot.sum())}  sel {int(selected.sum())}")
    return verdict

### VISUALIZATION ###
def generate_rotation_video(gaussians, scene, pipe, bg, original_size, model, USE_CUSTOM_MODEL, scale_factor=1.0, radius=1.0, height=0.0, fps=30, show_residuals=False, show_depth_map=False):    
    print("Generating video")
    test_cameras = scene.getTestCameras()
    frames = []
    if len(test_cameras) == 0:
        test_cameras = test_cameras[::13] # prendiamo 1 ogni 13
    total_cameras = len(test_cameras)
    current_camera = 0

    for viewpoint_cam in test_cameras:
        
        # Render della scena
        render_np = render(viewpoint_cam, gaussians, pipe, bg, USE_CUSTOM_MODEL, scale_factor=scale_factor)
        image = render_np["render"]
        depth_map = render_np["depth"]

        ### UPSCALE FUNC ####
        if USE_CUSTOM_MODEL:
            upscale_result = upscale_function(render_np, gaussians, viewpoint_cam, scale_factor, original_size, model, None)
            image = upscale_result["image"]
            residual_map = upscale_result["residual_map"]  # shape: [1,H,W]
            
            if show_depth_map:
                image = upscale_result["depth_map"]

            if show_residuals:
                # normalizzazione globale
                residuals_norm = residual_map / (residual_map.max() + 1e-8)
                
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

        # Conversione del tensore PyTorch in oggetto PIL Image prima del controllo di salvataggio
        if image.ndim == 3 and image.shape[0] == 3:
            image_np = image.permute(1,2,0).numpy()
            image_np = (image_np * 255).clip(0,255).astype('uint8')
            img = Image.fromarray(image_np, mode="RGB")

        elif image.ndim == 3 and image.shape[0] == 1:
            image_np = image[0].numpy()
            image_np = (image_np - image_np.min()) / (image_np.max() - image_np.min() + 1e-8)
            image_np = (image_np * 255).clip(0,255).astype('uint8')
            img = Image.fromarray(image_np, mode="L")

        # Blocco di salvataggio riposizionato e corretto con array NumPy
        if current_camera == total_cameras - 1:
            save_image(image_np, "_last")
        current_camera = current_camera + 1

        frames.append(img)
    
    # Salva il video MP4 usando PIL
    os.makedirs("output_saved", exist_ok=True)
    frames[0].save(
        "output_saved/model.gif",
        save_all=True,
        append_images=frames[1:],
        duration=800,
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
    os.makedirs("output_saved", exist_ok=True)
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
    os.makedirs("output_saved", exist_ok=True)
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
    os.makedirs("output_saved", exist_ok=True)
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
    os.makedirs("output_saved", exist_ok=True)
    if not tangent:
        plt.savefig("output_saved/gradient_hr.png", dpi=300)
    else:
        plt.savefig("output_saved/tangent_hr.png", dpi=300)
    plt.close()

def save_image(image, postfix=""):
    """
    Salva un'immagine RGB o scala di grigi su disco.

    Args:
        image: torch.Tensor o np.ndarray, valori in [0,1] o [0,255]
    """

    if isinstance(image, torch.Tensor):
        image = image.detach().cpu()
        
        # Rimuove tutte le dimensioni fittizie pari a 1 (es. da [1, 1, H, W] a [H, W])
        if image.ndim > 3:
            image = image.squeeze()
            
        if image.ndim == 3 and image.shape[0] == 3:
            image = image.permute(1, 2, 0)

        image = image.numpy()
    
    # Gestione nel caso in cui l'input sia già un array NumPy con dimensioni extra
    if isinstance(image, np.ndarray) and image.ndim > 3:
        image = image.squeeze()

    if image.dtype != np.uint8:
        image = np.clip(image, 0, 1)
        image = (image * 255).astype(np.uint8)

    img = Image.fromarray(image)
    os.makedirs("output_saved", exist_ok=True)
    img.save(f"output_saved/image{postfix}.png")
    print("Immagine crop salvata")

def save_depth(depth, postfix=""):
    """
    Salva una depth map su disco (normalizzata min-max in scala di grigi).

    Args:
        depth: torch.Tensor o np.ndarray, shape [1,1,H,W] / [1,H,W] / [H,W],
               valori in range arbitrario (profondità metrica).
    """

    if isinstance(depth, torch.Tensor):
        depth = depth.detach().cpu()

        # Rimuove tutte le dimensioni fittizie pari a 1 (es. da [1, 1, H, W] a [H, W])
        if depth.ndim > 2:
            depth = depth.squeeze()

        depth = depth.numpy()

    if isinstance(depth, np.ndarray) and depth.ndim > 2:
        depth = depth.squeeze()

    # Normalizzazione min-max a [0,1] (la depth non è già in [0,1])
    dmin, dmax = depth.min(), depth.max()
    if dmax - dmin > 1e-8:
        depth = (depth - dmin) / (dmax - dmin)
    else:
        depth = np.zeros_like(depth)

    depth = (depth * 255).astype(np.uint8)

    img = Image.fromarray(depth)  # 'L' grayscale
    os.makedirs("output_saved", exist_ok=True)
    img.save(f"output_saved/depth{postfix}.png")

class GifMaker:
    def __init__(self):
        # Buffer interno per memorizzare gli oggetti Image
        self._buffer = []

    def process_image(self, image, save=False, filename="output.gif", duration=500):
        
        # --- LOGICA DI CONVERSIONE (derivata dalla tua funzione) ---
        if isinstance(image, torch.Tensor):
            image = image.detach().cpu()
            # Se è (C, H, W), portalo a (H, W, C)
            if image.ndim == 3 and image.shape[0] == 3:
                image = image.permute(1, 2, 0)
            image = image.numpy()

        if image.dtype != np.uint8:
            # Assumiamo che se non è uint8 sia in range [0, 1]
            image = np.clip(image, 0, 1)
            image = (image * 255).astype(np.uint8)

        # Creazione oggetto PIL Image
        img_pil = Image.fromarray(image)
        
        # Aggiunta al buffer
        self._buffer.append(img_pil)

        # --- LOGICA DI SALVATAGGIO GIF ---
        if save:
            if not self._buffer:
                print("Buffer vuoto, nulla da salvare.")
                return

            # Assicuriamoci che la cartella di destinazione esista
            os.makedirs(os.path.dirname(filename) if os.path.dirname(filename) else ".", exist_ok=True)

            self._buffer[0].save(
                filename,
                save_all=True,
                append_images=self._buffer[1:],
                optimize=False,
                duration=duration,
                loop=0
            )
            print(f"GIF creata con {len(self._buffer)} frame e salvata in: {filename}")
            
            # Opzionale: svuota il buffer se vuoi ricominciare una nuova GIF da zero
            # self._buffer = []

### METRICHE ###
from skimage.metrics import structural_similarity as ssim_fn
import lpips

lpips_fn = lpips.LPIPS(net='vgg').cuda().eval()

def compute_metrics(image, gt):
    # image, gt: [3, H, W] in [0,1]
    # Il render grezzo del rasterizzatore puo' uscire da [0,1] (cielo, alte luci):
    # senza clamp lo sforo entra nell'MSE al quadrato e affossa il PSNR.
    image = image.clamp(0.0, 1.0)
    gt = gt.clamp(0.0, 1.0)

    mse = torch.mean((image - gt) ** 2)
    psnr = -10.0 * torch.log10(mse)

    # conversione per skimage: [H, W, C] e CPU numpy
    image_np = image.detach().cpu().permute(1, 2, 0).numpy()
    gt_np = gt.detach().cpu().permute(1, 2, 0).numpy()

    # Finestra gaussiana 11x11 sigma=1.5: e' la convenzione usata in 3DGS/NeRF,
    # i default di skimage (finestra uniforme 7x7) danno numeri non confrontabili.
    ssim_val = ssim_fn(image_np, gt_np, data_range=1.0, channel_axis=2,
                       gaussian_weights=True, sigma=1.5, use_sample_covariance=False)

    # lpips.LPIPS si aspetta input in [-1,1]: con immagini in [0,1] serve normalize=True.
    lpips_val = lpips_fn(image.unsqueeze(0), gt.unsqueeze(0), normalize=True).item()

    return psnr.item(), ssim_val.item(), lpips_val

# usare questo per farlo fuznionare: python train.py -s data/bicycle/images_8 --eval
def evaluate_dataset(scene, render_func, pipe, background, model, USE_CUSTOM_MODEL, scale_factor, original_size, elapsed=None):
    psnr_list = []
    ssim_list = []
    lpips_list = []

    # tipicamente scene.getTestCameras() nel repo 3DGS
    test_cameras = scene.getTestCameras() 
    print(f"Test Cameras: {test_cameras}")

    for cam in tqdm(test_cameras, desc="Evaluating"):
        gt_image = cam.original_image.cuda()
        
        render_pkg = render_func(cam, scene.gaussians, pipe, background, USE_CUSTOM_MODEL, scale_factor=scale_factor)
        image = render_pkg["render"]
        
        if USE_CUSTOM_MODEL:
            upscale_result = upscale_function(render_pkg, scene.gaussians, cam, scale_factor, original_size, model, None)
            image = upscale_result["image"]

        psnr, ssim, lpips_val = compute_metrics(image, gt_image)

        psnr_list.append(psnr)
        ssim_list.append(ssim)
        lpips_list.append(lpips_val)

    print("---- Evaluation Results ----")
    print(f"PSNR: {sum(psnr_list)/len(psnr_list):.4f}\nSSIM: {sum(ssim_list)/len(ssim_list):.4f}\nLPIPS: {sum(lpips_list)/len(lpips_list):.4f}\nNG: {scene.gaussians.get_xyz.shape[0]}\nTime: {tqdm.format_interval(elapsed)}")

def evaluate_dataset_on_gt(scene, render_func, pipe, background, model, USE_CUSTOM_MODEL, scale_factor, original_size):
    psnr_list = []
    ssim_list = []
    lpips_list = []

    # tipicamente scene.getTestCameras() nel repo 3DGS
    test_cameras = scene.getTestCameras() 
    print(f"Test Cameras: {test_cameras}")

    for cam in tqdm(test_cameras, desc="Evaluating"):
        gt_image = cam.original_image.cuda()

        if USE_CUSTOM_MODEL:
            # stesso input del training: GT ridotta, non il render
            H_lr = cam.image_height // scale_factor
            W_lr = cam.image_width // scale_factor
            lr_input = downscale(gt_image, (H_lr, W_lr)).unsqueeze(0)
            image = model(lr_input)["image"].squeeze(0)
            #image = model_forward(model, lr_input, cam)["image"].squeeze(0)
        else:
            # separate_sh come in training, per usare lo stesso percorso del rasterizzatore
            image = render_func(cam, scene.gaussians, pipe, background, USE_CUSTOM_MODEL,
                                scale_factor=scale_factor,
                                separate_sh=SPARSE_ADAM_AVAILABLE)["render"]

        psnr, ssim, lpips_val = compute_metrics(image, gt_image)

        psnr_list.append(psnr)
        ssim_list.append(ssim)
        lpips_list.append(lpips_val)

    print("---- Evaluation Results ----")
    print(f"PSNR: {sum(psnr_list)/len(psnr_list):.4f}\nSSIM: {sum(ssim_list)/len(ssim_list):.4f}\nLPIPS: {sum(lpips_list)/len(lpips_list):.4f}")

def evaluate_multiscale(scale, model, scene, render_func, pipe, background, make_video=True, gif_duration=800):
    """Valuta la pipeline a una scala di rasterizzazione arbitraria, sfruttando il LIIF.

    `scale` in (0, 1]: frazione della risoluzione GT a cui si rasterizza.
    scale=1.0 -> render a piena risoluzione (upscale x1, il LIIF gira comunque);
    scale=0.5 -> render a meta' e upscale x2; scale=0.1 -> render a 1/10 e upscale x10.

    L'upscale chiede al modello ESATTAMENTE la dimensione della GT (`out_size`), non un
    fattore: il rasterizzatore tronca (`int(H/scale_factor)`), quindi a scale non divisorie
    un `scale=1/s` darebbe ±1 pixel di sfasamento e metriche non confrontabili.

    Accanto al modello misura sempre la bicubica sullo STESSO render LR: e' il baseline
    banale, senza il quale il numero assoluto a una data scala non dice nulla.

    Ritorna un dict con le medie (utile per costruire la curva qualita'-vs-scala).
    """
    assert 0.0 < scale <= 1.0, f"scale deve stare in (0, 1], ricevuto {scale}"

    scale_factor = 1.0 / scale  # il render lo usa come divisore della risoluzione

    psnr_list, ssim_list, lpips_list = [], [], []
    psnr_bic, ssim_bic, lpips_bic = [], [], []
    frames = []
    frames_bic = []
    lr_shape = None

    test_cameras = scene.getTestCameras()
    tag = f"_s{scale:.3f}_x{scale_factor:.2f}"

    with torch.no_grad():
        for cam in tqdm(test_cameras, desc=f"Evaluating scale {scale:.3f} (x{scale_factor:.2f})"):
            gt_image = cam.original_image.cuda()
            out_size = gt_image.shape[-2:]  # la GT e' il tetto: si sale sempre e solo fin li'

            render_pkg = render_func(cam, scene.gaussians, pipe, background, True,
                                     scale_factor=scale_factor,
                                     separate_sh=SPARSE_ADAM_AVAILABLE)
            image_lr = render_pkg["render"]
            lr_shape = tuple(image_lr.shape[-2:])

            if cam.alpha_mask is not None:
                image_lr = image_lr * downscale(cam.alpha_mask.cuda(), lr_shape)

            image_sr = model(image_lr.unsqueeze(0), out_size=out_size)["image"].squeeze(0)
            image_bic = upscale_bicubical(image_lr, out_size)

            p, s, l = compute_metrics(image_sr, gt_image)
            psnr_list.append(p); ssim_list.append(s); lpips_list.append(l)

            p_b, s_b, l_b = compute_metrics(image_bic, gt_image)
            psnr_bic.append(p_b); ssim_bic.append(s_b); lpips_bic.append(l_b)

            if make_video:
                frame = image_sr.clamp(0, 1).detach().cpu().permute(1, 2, 0).numpy()
                frames.append(Image.fromarray((frame * 255).astype(np.uint8), mode="RGB"))
                frame_b = image_bic.clamp(0, 1).detach().cpu().permute(1, 2, 0).numpy()
                frames_bic.append(Image.fromarray((frame_b * 255).astype(np.uint8), mode="RGB"))

    n = len(test_cameras)
    result = {
        "scale": scale, "upscale_factor": scale_factor, "lr_shape": lr_shape,
        "psnr": sum(psnr_list) / n, "ssim": sum(ssim_list) / n, "lpips": sum(lpips_list) / n,
        "psnr_bicubic": sum(psnr_bic) / n, "ssim_bicubic": sum(ssim_bic) / n,
        "lpips_bicubic": sum(lpips_bic) / n,
    }

    print(f"---- Multiscale eval: render {scale:.3f} ({lr_shape[1]}x{lr_shape[0]}) -> upscale x{scale_factor:.2f} ----")
    print(f"model   PSNR: {result['psnr']:.4f}  SSIM: {result['ssim']:.4f}  LPIPS: {result['lpips']:.4f}")
    print(f"bicubic PSNR: {result['psnr_bicubic']:.4f}  SSIM: {result['ssim_bicubic']:.4f}  LPIPS: {result['lpips_bicubic']:.4f}")
    print(f"NG: {scene.gaussians.get_xyz.shape[0]}")

    if make_video and frames:
        save_image(np.array(frames[-1]), f"_multiscale{tag}")
        os.makedirs("output_saved", exist_ok=True)
        path = f"output_saved/model{tag}.gif"
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=gif_duration, loop=1)
        print(f"Video salvato: {path}")

        # stessa vista, stesso render LR, ma upscalata con la bicubica: e' il baseline
        # banale, va guardato accanto al modello e non da solo
        save_image(np.array(frames_bic[-1]), f"_multiscale{tag}_bicubic")
        #path_bic = f"output_saved/bicubic{tag}.gif"
        #frames_bic[0].save(path_bic, save_all=True, append_images=frames_bic[1:],
        #                   duration=gif_duration, loop=1)
        #print(f"Video salvato: {path_bic}")

    return result

def evaluate_single_camera(image, gt_image):
    psnr, ssim, lpips_val = compute_metrics(image, gt_image)

    print("---- Evaluation Results ----")
    print(f"PSNR: {psnr:.4f}\nSSIM: {ssim:.4f}\nLPIPS: {lpips_val:.4f}")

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
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[7_000, 15_000, 30_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[7_000, 15_000, 30_000])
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
