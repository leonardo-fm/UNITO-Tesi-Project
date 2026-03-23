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
from random import randint
from utils.loss_utils import l1_loss, ssim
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
    scale_factor = 2 if USE_CUSTOM_MODEL else 1 # MODIFICARE QUI L'AUMENTO DI RENDERING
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

        if (USE_CUSTOM_MODEL):
            #### UPSCALE FUNC ####
            result_cnn = upscale_function(image, depth_map, model)
            image = result_cnn["image"]

        if viewpoint_cam.alpha_mask is not None:
            alpha_mask = viewpoint_cam.alpha_mask.cuda()
            image = image * alpha_mask

        # Loss
        sr_image = image
        gt_image = viewpoint_cam.original_image.cuda()

        Ll1 = l1_loss(sr_image, gt_image)
        if USE_CUSTOM_MODEL:
            residual_map = result_cnn["residuals_map"]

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

            #if USE_CUSTOM_MODEL and iteration % 200 == 0:
            #    #generate_rotation_video(gaussians, scene, pipe, bg, model, USE_CUSTOM_MODEL, scale_factor=scale_factor)
            #    #visualize_gradient(render_pkg, tangent=True, sample_step=2, vector_scale=0.4)
            #    #generate_tangent_field(render_pkg, gaussians, viewpoint_cam, sample_step=10, vector_scale=0.2)
            #    #save_pixel_debug(render_pkg["custom_viewspace_points"], render_pkg["render"])
            #    #sys.exit(0)

            # Log and save
            # si rompe per via del pezzo in più di tangent
            #training_report(tb_writer, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, render, (pipe, background, 1., SPARSE_ADAM_AVAILABLE, None, dataset.train_test_exp), dataset.train_test_exp)
            if (iteration in saving_iterations):
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                #scene.save(iteration) 
                ######################## SALVIAMO ANCHE IL VIDEO QUI ########################
                generate_rotation_video(gaussians, scene, pipe, bg, model, USE_CUSTOM_MODEL, scale_factor=scale_factor, show_residuals=False)
                if USE_CUSTOM_MODEL:
                    #generate_tangent_field(render_pkg, gaussians, viewpoint_cam, sample_step=10, vector_scale=0.2)
                    sys.exit(0)

            # Densification
            if iteration < opt.densify_until_iter:
                # Keep track of max radii in image-space for pruning
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)
                reset_opacity = iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians_residual = compute_gaussian_residual(residual_map, render_pkg, gaussians, depth_balance=depth_balance) if USE_CUSTOM_MODEL else None
                    gaussians.densify_and_prune(opt.densify_grad_threshold, 0.005, scene.cameras_extent, size_threshold, radii, gaussians_residual, residual_threshold, USE_CUSTOM_MODEL)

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

def upscale_function(image, depth_map, model):
    ##### UPSCALE #####
    result = cnn_upscale(image, depth_map, model)
    return result

def cnn_upscale(image, depth_map, model):
    image = image.unsqueeze(0)
    depth = depth_map.unsqueeze(0)
    
    # normalizzazione depth
    depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
    
    # caloliamo la mappa per il gradiente del colore
    # color_grad = compute_color_gradient(image)
    image = torch.cat([image, depth], dim=1)
    
    result_cnn = model(image)
    image = result_cnn["image"].squeeze(0)
    residuals_map = result_cnn["residuals_map"].squeeze(0)

    return {"image": image, "residuals_map": residuals_map}

def generate_rotation_video(gaussians, scene, pipe, bg, model, USE_CUSTOM_MODEL, scale_factor=1.0, radius=1.0, height=0.0, fps=30, show_residuals=False):    
    print("Generating video")
    frames = []
    test_cameras = scene.getTrainCameras()
    skip = 0

    for viewpoint_cam in test_cameras:
        skip += 1
        if skip % 13 != 0:
            continue        
        
        # Render della scena
        render_np = render(viewpoint_cam, gaussians, pipe, bg, USE_CUSTOM_MODEL, scale_factor=scale_factor)
        image = render_np["render"]
        depth_map = render_np["depth"]

        ### UPSCALE FUNC ####
        if USE_CUSTOM_MODEL:
            result_cnn = upscale_function(image, depth_map, model)
            image = result_cnn["image"]
            residuals_map = result_cnn["residuals_map"]  # shape: [1,H,W]

            if show_residuals:
                # 1 canale, espandi a 3
                residuals_map_rgb = residuals_map.repeat(3, 1, 1)
                
                # funzione esponenziale: enfatizza residui alti
                gamma = 3.0  # più alto gamma, più solo residui grandi diventano rossi
                residuals_scaled = residuals_map ** gamma

                # crea maschera rossa
                red_mask = torch.zeros_like(image)
                red_mask[0:1, :, :] = residuals_scaled  # canale R

                # combinazione con immagine originale
                alpha = 0.7  # intensità della colorazione rossa
                image = (1 - alpha) * image + alpha * red_mask

        # ora dovrebbe essere [C,H,W], fai permute
        image = image.permute(1,2,0).detach().cpu().numpy()  # [H,W,C]
        image = (image * 255).clip(0,255).astype('uint8')
        img = Image.fromarray(image)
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

def generate_tangent_field(render_pkg, gaussians, camera, sample_step=1, vector_scale=1.0):
    viewspace_points = render_pkg["custom_viewspace_points"]
    
    image = render_pkg["render"]
    H, W = image.shape[-2:]
    
    visibility_filter = render_pkg["visibility_filter"]

    # 1. Filtriamo le Gaussiane: solo quelle visibili e campionate
    indices = torch.where(visibility_filter)[0]
    if len(indices) == 0:
        print("Nessuna gaussiana visibile trovata per il plot.")
        return

    # 2. Recupera punti 2D (già proiettati in fase di rendering) e tangenti 3D
    points_2d = viewspace_points[indices][::sample_step].cpu().detach()
    print(points_2d.min(dim=0), points_2d.max(dim=0))
    t_3d = gaussians._tangent[indices][::sample_step].cpu().detach() # Supponendo sia [N, 3]
    w = torch.zeros(t_3d.shape[0], 1)
    t_4d = torch.cat([t_3d, w], dim=1)  # [N,4]
    
    # 3. Trasformiamo le tangenti 3D nello spazio camera
    # Usiamo solo la parte di rotazione della world_view_transform
    # Nota: le matrici in Gaussian Splatting sono spesso trasposte [4, 4]
    P = camera.full_proj_transform.cpu().detach()
    V = camera.world_view_transform.cpu().detach()
    
    # Moltiplicazione:
    #t_proj = t_4d @ V
    #t_view = t_proj @ P
    #t_view = (P @ V @ t_4d.T).T # [N,4]
    t_view = (V[:3, :3] @ t_3d.T).T

    #norm = np.linalg.norm(t_view, axis=1, keepdims=True)
    #t_view = t_view / (norm + 1e-8)  # Avoid division by zero
    print(t_view)
    
    # 3. Estraiamo solo le componenti X e Y per la proiezione "semplice"
    # Nota: Invertiamo ty se l'asse Y dell'immagine è invertito rispetto allo spazio camera
    tx = t_view[:, 0]
    ty = -t_view[:, 1] # Invertiamo per matchare l'asse Y dei pixel

    norm = torch.sqrt(tx**2 + ty**2).cpu().numpy()
    scale = np.max(norm) + 1e-8
    tx = tx / scale
    ty = ty / scale

    # Coordinate pixel
    x = points_2d[:, 0]
    y = points_2d[:, 1]

    # Visualizzazione
    plt.figure(figsize=(10,10))
    img_disp = image.cpu().permute(1,2,0).numpy()
    plt.imshow(img_disp)
    
    # Usiamo quiver per disegnare i vettori proiettati
    plt.quiver(x, y, tx, ty, 
                color='red', 
                angles='xy', 
                scale_units='xy', 
                width=0.002,
                scale=vector_scale)
    
    plt.axis('off')
    plt.tight_layout()
    plt.savefig("output_saved/gradient.png", dpi=300)
    plt.close()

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

def compute_color_gradient(image):
    """
    image: tensor (B, 3, H, W)
    ritorna: tensor (B, 1, H, W) gradiente combinato dei colori
    """
    # kernel Sobel per gradiente orizzontale e verticale
    sobel_x = torch.tensor([[1, 0, -1],
                            [2, 0, -2],
                            [1, 0, -1]], dtype=torch.float32).view(1,1,3,3)
    sobel_y = torch.tensor([[1, 2, 1],
                            [0, 0, 0],
                            [-1, -2, -1]], dtype=torch.float32).view(1,1,3,3)
    
    sobel_x = sobel_x.to(image.device)
    sobel_y = sobel_y.to(image.device)
    
    grads = []
    for c in range(3):
        channel = image[:, c:c+1, :, :]
        gx = F.conv2d(channel, sobel_x, padding=1)
        gy = F.conv2d(channel, sobel_y, padding=1)
        grad = torch.sqrt(gx**2 + gy**2 + 1e-6)
        grads.append(grad)
    
    # combinazione dei tre canali in un singolo gradiente (media)
    grad_combined = torch.mean(torch.stack(grads, dim=0), dim=0)
    return grad_combined  # (B,1,H,W)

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
