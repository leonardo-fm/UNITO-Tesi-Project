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

def stft_loss(sr_image, gt_image, n_fft=32, hop_length=16, window_size=32):
    """
    sr_image, gt_image: (C, H, W), valori in [0,1]
    n_fft: numero di punti FFT
    hop_length: salto tra le finestre
    window_size: dimensione finestra quadrata
    """
    C, H, W = sr_image.shape
    loss = 0.0
    
    # creiamo una finestra rettangolare 2D (Hamming)
    window = torch.hann_window(window_size, device=sr_image.device).unsqueeze(0)  # 1D
    window2d = window.t() @ window  # outer product → finestra 2D
    
    # ------ un solo canale a caso
    rand_channel = torch.randint(low=0, high=C, size=(1,)).item()
    # estrai canale
    sr_ch = sr_image[rand_channel:rand_channel+1]
    gt_ch = gt_image[rand_channel:rand_channel+1]
    
    # unfold per ottenere patch
    sr_patches = sr_ch.unfold(1, window_size, hop_length).unfold(2, window_size, hop_length)  # (1, H_patch, W_patch, ws, ws)
    gt_patches = gt_ch.unfold(1, window_size, hop_length).unfold(2, window_size, hop_length)
    
    # dimensioni: (1, num_h, num_w, ws, ws) → (num_patches, ws, ws)
    num_h, num_w = sr_patches.shape[1], sr_patches.shape[2]
    sr_patches = sr_patches.contiguous().view(-1, window_size, window_size)
    gt_patches = gt_patches.contiguous().view(-1, window_size, window_size)
    
    # applichiamo la finestra 2D
    sr_patches = sr_patches * window2d
    gt_patches = gt_patches * window2d
    
    # FFT 2D sulle patch
    sr_fft = torch.fft.fft2(sr_patches)
    gt_fft = torch.fft.fft2(gt_patches)
    
    # confronto modulo
    sr_mag = torch.abs(sr_fft)
    gt_mag = torch.abs(gt_fft)
    loss += F.l1_loss(sr_mag, gt_mag)

    #for c in range(C):
    #    # estrai canale
    #    sr_ch = sr_image[c:c+1]
    #    gt_ch = gt_image[c:c+1]
    #    
    #    # unfold per ottenere patch
    #    sr_patches = sr_ch.unfold(1, window_size, hop_length).unfold(2, window_size, hop_length)  # (1, H_patch, W_patch, ws, ws)
    #    gt_patches = gt_ch.unfold(1, window_size, hop_length).unfold(2, window_size, hop_length)
    #    
    #    # dimensioni: (1, num_h, num_w, ws, ws) → (num_patches, ws, ws)
    #    num_h, num_w = sr_patches.shape[1], sr_patches.shape[2]
    #    sr_patches = sr_patches.contiguous().view(-1, window_size, window_size)
    #    gt_patches = gt_patches.contiguous().view(-1, window_size, window_size)
    #    
    #    # applichiamo la finestra 2D
    #    sr_patches = sr_patches * window2d
    #    gt_patches = gt_patches * window2d
    #    
    #    # FFT 2D sulle patch
    #    sr_fft = torch.fft.fft2(sr_patches)
    #    gt_fft = torch.fft.fft2(gt_patches)
    #    
    #    # confronto modulo
    #    sr_mag = torch.abs(sr_fft)
    #    gt_mag = torch.abs(gt_fft)
    #    loss += F.l1_loss(sr_mag, gt_mag)
    
    return loss / C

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

    # preprocessing iniziale prima del training ###################################
    hr_images_cache = {}
    view_loss_ema = {}
    dataset_path = "data/mensola/images"  # cartella delle HR

    # lr (800, 792)
    # lrm (796, 798)
    # hr (796, 797)
    # mensola lr (452, 844)
    # mensola (448, 822)
    target_size = (448, 822)  # completamente a caso ma va bene

    for img_name in os.listdir(dataset_path):
        if not img_name.endswith((".png", ".jpg")):
            continue
        img_path = os.path.join(dataset_path, img_name)
        img = Image.open(img_path).convert("RGB")
        img = img.resize(target_size, Image.Resampling.BICUBIC)
        img_tensor = transforms.ToTensor()(img).cuda()  # o .to(args.data_device)
        
        # salva l'immagine HR
        hr_images_cache[img_name] = img_tensor
        view_loss_ema[img_name] = 1
    
    # diamo un peso maggiore alle immagini errate e viceversa
    global_loss_ema = 0.0
    alpha_loss_ema = 0.1
    w_min = 0.2
    w_max = 4.0

    ###################################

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

        render_pkg = render(viewpoint_cam, gaussians, pipe, bg, use_trained_exp=dataset.train_test_exp, separate_sh=SPARSE_ADAM_AVAILABLE, scale_factor=1) # 4
        image, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]

        # if viewpoint_cam.alpha_mask is not None:
        #     alpha_mask = viewpoint_cam.alpha_mask.cuda()
        #     image = image * alpha_mask
        
        alpha_mask = render_pkg["alpha_mask"].cuda()
        image = image * alpha_mask

        # Select lr
        #sr_image = image
        #sr_image = autoencoder(F.interpolate(image.unsqueeze(0), size=(200, 200), mode='bilinear', align_corners=False))
        #sr_image = autoencoder(image)
        #sr_image = bicubic_resize(F.interpolate(image.unsqueeze(0), size=(200, 200), mode='bilinear', align_corners=False), 4)
        #sr_image = F.interpolate(image.unsqueeze(0), size=(800, 800), mode='nearest')
        #sr_image = sr_image.squeeze(0)

        # supponiamo sr_image sia un tensor (C, H, W) in [0,1]
        # assicuriamoci che non ci siano NaN/Inf
        # sr_image = torch.clamp(sr_image, 0.0, 1.0)
        # sr_image[torch.isnan(sr_image)] = 0
        # sr_image[torch.isinf(sr_image)] = 0
        # img = (sr_image * 255).byte().permute(1, 2, 0).cpu().numpy()
        # pil_img = Image.fromarray(img)
        # pil_img.save("output_saved/upscaled4.png")

        # Loss
        sr_image = image

        # Select gt
        #target_h = sr_image.shape[1]
        #target_w = sr_image.shape[2]
        #image_name = viewpoint_cam.image_name
        #hr_path = os.path.join("data/lego/images", image_name)
        #hr_image = Image.open(hr_path).convert("RGB")
        #hr_image = hr_image.resize((target_w, target_h), Image.Resampling.BICUBIC)        
        #gt_image = transforms.ToTensor()(hr_image).cuda()
        
        gt_image = hr_images_cache[viewpoint_cam.image_name]
        # gt_image = viewpoint_cam.original_image.cuda()

        Ll1 = l1_loss(sr_image, gt_image)
        if FUSED_SSIM_AVAILABLE:
            ssim_value = fused_ssim(sr_image.unsqueeze(0), gt_image.unsqueeze(0))
        else:
            ssim_value = ssim(sr_image, gt_image)

        # nuovo termine Fourier
        Lf = stft_loss(sr_image, gt_image)
        lambda_stft = getattr(opt, "lambda_stft", 0.1)
        lambda_stft = 0.1

        # numero gaussiane
        N = gaussians.get_xyz.shape[0]
        N_ref = 135000  # ad esempio con 3DGS normale
        N_norm = N / N_ref
        lambda_count = getattr(opt, "lambda_count", 0.1)
        lambda_count = 0

        # Loss function
        loss = ((1.0 - opt.lambda_dssim) * Ll1 
            + opt.lambda_dssim * (1.0 - ssim_value)
            + lambda_stft * Lf
            + lambda_count * N_norm)

        #prev = view_loss_ema.get(viewpoint_cam.image_name, base_loss.detach())
        #view_loss_ema[viewpoint_cam.image_name] = (1 - alpha_loss_ema) * prev + alpha_loss_ema * base_loss.detach()
        #global_loss_ema = (1 - alpha_loss_ema) * global_loss_ema + alpha_loss_ema * base_loss.detach()
        #ratio = view_loss_ema[viewpoint_cam.image_name] / (global_loss_ema + 1e-8)
        #w_view = torch.clamp(ratio, min=w_min, max=w_max)
        #loss = w_view * base_loss
                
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

            # Log and save
            training_report(tb_writer, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, render, (pipe, background, 1., SPARSE_ADAM_AVAILABLE, None, dataset.train_test_exp), dataset.train_test_exp)
            if (iteration in saving_iterations):
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)

            # --- Modifica della densificazione ---
            #if iteration < opt.densify_until_iter:
            #    # Keep track of max radii in image-space for pruning
            #    gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
            #    gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)
#
            #    if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
            #        # Modulo che regola la soglia di densificazione in base alla penalizzazione
            #        # più alto lambda_count_norm -> più difficile aggiungere gaussiane
            #        lambda_count_norm = min(1.0, lambda_count * N_norm)  # normalizza tra 0 e 1 #### QUI VIENE COLLEGATO ####
            #        effective_grad_threshold = opt.densify_grad_threshold * (1.0 + lambda_count_norm)  # soglia più alta = meno densificazione
#
            #        size_threshold = 20 if iteration > opt.opacity_reset_interval else None
            #        gaussians.densify_and_prune(
            #            max_grad=effective_grad_threshold,
            #            min_opacity=0.005,
            #            extent=scene.cameras_extent,
            #            max_screen_size=size_threshold,
            #            radii=radii,
            #            lambda_count_norm=lambda_count_norm
            #        )
#
            #    if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
            #        gaussians.reset_opacity()

            # Densification
            if iteration < opt.densify_until_iter:
                # Keep track of max radii in image-space for pruning
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(opt.densify_grad_threshold, 0.005, scene.cameras_extent, size_threshold, radii, max(0, min(iteration/(opt.densify_until_iter), 1)))
                
                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()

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

            #if iteration % 1 == 0:
            #optimizer_autoencoder.step()
            #optimizer_autoencoder.zero_grad(set_to_none=True)

            if (iteration in checkpoint_iterations):
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")

def split_prob_lin(i, max_iter=7000, gamma=4):
    t = min(max(i / max_iter, 0.0), 1.0)
    return t ** gamma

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
