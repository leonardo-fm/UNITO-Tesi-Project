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
import time
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams
from PIL import Image
import torch.nn.functional as F
import random
import numpy as np
from cnn_models import cnn_model_v3 as cnn_model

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

    ################## METODO: TRAINING A BASSA RISOLUZIONE + UPSCALER ###################
    USE_CUSTOM_MODEL = True # True: render a bassa risoluzione + upscaler; False: 3DGS standard
    scale_factor = dataset.scale_factor if USE_CUSTOM_MODEL else 1 # fattore di riduzione della risoluzione di render (da --scale_factor)
    original_size = viewpoint_stack[0].original_image.shape[-2:] # (H, W)

    # python train.py -s data/bicycle/images_8 --eval --opacity_reset_interval 31000
    # Metodo di upscaling: "cnn" (modello appreso, default) oppure baseline ANALITICA PURA
    # ("bicubic"/"nearest"/"lanczos"): niente CNN, le gaussiane si allenano solo a bassa
    # risoluzione (loss low-res) e il render viene portato a full-res col metodo analitico
    # scelto in valutazione. USE_CNN spegne tutti i blocchi dell'upscaler appreso.
    ANALYTIC_FNS = {"bicubic": upscale_bicubical, "nearest": upscale_nearest, "lanczos": upscale_lanczos}
    ANALYTIC_UPSCALE = dataset.upscale != "cnn"
    if ANALYTIC_UPSCALE and dataset.upscale not in ANALYTIC_FNS:
        raise ValueError(f"--upscale sconosciuto: {dataset.upscale!r} (usa: cnn|bicubic|nearest|lanczos)")
    analytic_fn = ANALYTIC_FNS.get(dataset.upscale)
    USE_CNN = USE_CUSTOM_MODEL and not ANALYTIC_UPSCALE

    # Modello principale della tesi: la CNN (cnn_model_v3). Creato solo in modalità "cnn".
    # Base dell'upscaler: dataset.base ("bicubic" default, "srcnn" = SRCNN frozen, TODO 1A).
    model = None
    optimizer_upscale = None
    if USE_CNN:
        srcnn_weights = None
        if dataset.base == "srcnn":
            srcnn_weights = dataset.srcnn_weights or f"cnn_models/weights/srcnn_x{scale_factor}.pth"
        model = cnn_model.GaussianImplicitUpscaler(hidden_dim=64, upscale_factor=scale_factor,
                    final_size=original_size,
                    base=dataset.base, srcnn_weights=srcnn_weights).cuda()
        optimizer_upscale = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)
    RESOLUTION_RANGE=[scale_factor, scale_factor]
    RESOLUTION_MIN, RESOLUTION_MAX = min(RESOLUTION_RANGE), max(RESOLUTION_RANGE)
    RESOLUTION_VARIABLE = USE_CNN and RESOLUTION_MIN != RESOLUTION_MAX
    RESOLUTION_START = 15000
    print(f"[PARAMETRI]\n|scale_factor={scale_factor}|base={dataset.base}|upscale={dataset.upscale}")
    ###############################################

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

        # Scala di rasterizzazione dell'iterazione
        current_scale_factor = scale_factor
        if RESOLUTION_VARIABLE and iteration > RESOLUTION_START:
            current_scale_factor = random.uniform(RESOLUTION_MIN, RESOLUTION_MAX)

        #### 3DGS ####
        render_pkg = render(viewpoint_cam, gaussians, pipe, bg, use_trained_exp=dataset.train_test_exp,
                                separate_sh=SPARSE_ADAM_AVAILABLE, scale_factor=current_scale_factor)
        image, viewspace_point_tensor, visibility_filter, radii, depth_map = render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"], render_pkg["depth"]

        gt_full = viewpoint_cam.original_image.cuda()
        gt_image = gt_full

        if viewpoint_cam.alpha_mask is not None:
            alpha_mask = viewpoint_cam.alpha_mask.cuda()
            if USE_CUSTOM_MODEL:
                alpha_mask = downscale(alpha_mask, image.shape[-2:])
                image = image * alpha_mask
            else:
                image = image * alpha_mask

        # Loss
        lr_image = image
        lr_target = gt_image

        if USE_CUSTOM_MODEL:
            # supervisione a bassa risoluzione: GT full-res ridotta alla risoluzione di render
            lr_target = downscale(gt_image, image.shape[-2:])

        if opt.single_loss_no_detach and USE_CNN:
            # ===== OPZIONE A: loss UNICA end-to-end, NO detach, nessuna loss low-res =====
            # Il gradiente della loss full-res risale all'upscaler E alle gaussiane.
            upscale_result = upscale_function(render_pkg, gaussians, viewpoint_cam, current_scale_factor, original_size, model, iteration)
            image_su = upscale_result["image"]
            if opt.sr_loss == "l1":
                loss = l1_loss(image_su, gt_image)
            elif opt.sr_loss == "dssim":
                l1_su = l1_loss(image_su, gt_image)
                if FUSED_SSIM_AVAILABLE:
                    ssim_su = fused_ssim(image_su.unsqueeze(0), gt_image.unsqueeze(0))
                else:
                    ssim_su = ssim(image_su, gt_image)
                loss = (1.0 - opt.lambda_dssim) * l1_su + opt.lambda_dssim * (1.0 - ssim_su)
            else:  # "l2" (MSE)
                loss = F.mse_loss(image_su, gt_image)
            Ll1depth = 0
            optimizer_upscale.zero_grad()
            loss.backward()               # grad su gaussiane E upscaler
            optimizer_upscale.step()      # step upscaler; le gaussiane steppano nel blocco finale
            ema_loss_for_log_cnn = 0.4 * loss.item() + 0.6 * ema_loss_for_log_cnn
            ema_psnr_for_log_cnn = 10 * torch.log10(1**2 / F.mse_loss(image_su, gt_image))
        else:
            # ===== BASELINE (verificato): due loss, upscaler su render DETACHED =====
            Ll1 = l1_loss(lr_image, lr_target)
            if FUSED_SSIM_AVAILABLE:
                ssim_value = fused_ssim(lr_image.unsqueeze(0), lr_target.unsqueeze(0))
            else:
                ssim_value = ssim(lr_image, lr_target)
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

            image_su = None
            #### UPSCALER (ottimizzatore separato, su render DETACHED) ####
            if USE_CNN:
                render_pkg_detached = {k: (v.detach() if isinstance(v, torch.Tensor) else v) for k, v in render_pkg.items()}
                upscale_result = upscale_function(render_pkg_detached, gaussians, viewpoint_cam, current_scale_factor, original_size, model, iteration)
                image_su = upscale_result["image"]
                # loss dell'upscaler governata da --sr_loss (default l2=MSE, tesi eq. 5.3)
                if opt.sr_loss == "l1":
                    loss_sr = l1_loss(image_su, gt_image)
                elif opt.sr_loss == "dssim":
                    l1_su = l1_loss(image_su, gt_image)
                    if FUSED_SSIM_AVAILABLE:
                        ssim_su = fused_ssim(image_su.unsqueeze(0), gt_image.unsqueeze(0))
                    else:
                        ssim_su = ssim(image_su, gt_image)
                    loss_sr = (1.0 - opt.lambda_dssim) * l1_su + opt.lambda_dssim * (1.0 - ssim_su)
                else:  # "l2" (MSE)
                    loss_sr = F.mse_loss(image_su, gt_image)
                optimizer_upscale.zero_grad()
                loss_sr.backward()
                optimizer_upscale.step()
                ema_loss_for_log_cnn = 0.4 * loss_sr.item() + 0.6 * ema_loss_for_log_cnn
                ema_psnr_for_log_cnn = 10 * torch.log10(1**2 / F.mse_loss(image_su, gt_image))

        iter_end.record()

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            #ema_Ll1depth_for_log = 0.4 * Ll1depth + 0.6 * ema_Ll1depth_for_log
            ema_psnr_for_log = 10 * torch.log10(1**2 / F.mse_loss(lr_image, lr_target))

            if iteration % 10 == 0:
                if USE_CNN:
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

            # Log and save
            if (iteration in saving_iterations):
                gt_image = viewpoint_cam.original_image.cuda()
                save_image(gt_image, "_gt")

                if USE_CNN:
                    sr_image = image_su
                    save_image(sr_image)
                    save_depth(depth_map)
                else:
                    save_image(lr_image)
                    save_depth(render_pkg["depth"])

                print("\n#====# Training arrived at {} iterations #====#".format(iteration))
                evaluate_dataset(scene, render, pipe, bg, model, USE_CNN, scale_factor, original_size, elapsed=progress_bar.format_dict['elapsed'], analytic_fn=analytic_fn)

            # Densification
            if iteration < opt.densify_until_iter:
                # Keep track of max radii in image-space for pruning
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)
                reset_opacity = iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    extent = scene.cameras_extent
                    gaussians.densify_and_prune(opt.densify_grad_threshold, 0.005, extent, size_threshold, radii)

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

def upscale_nearest(image, original_size, ignore=False):
    if ignore:
        return image

    # F.interpolate richiede un batch [B, C, H, W]
    if len(image.shape) == 3:
        image = image.unsqueeze(0)

    # mode='nearest': nessuna interpolazione, ripete il pixel piu' vicino.
    # Baseline non-appresa piu' povera (blocchettosa) -> riferimento inferiore in
    # tabella. 'nearest' non accetta align_corners. GPU-native come la bicubica.
    upscaled = F.interpolate(image, size=original_size, mode='nearest')

    # Rimuoviamo la dimensione batch e torniamo a [C, H, W]
    return upscaled.squeeze(0).clamp(0, 1) # clamp per coerenza con le altre basi

def upscale_lanczos(image, original_size, ignore=False):
    if ignore:
        return image

    # Lanczos (sinc finestrato, a=3) NON e' supportato da F.interpolate (modi:
    # nearest/linear/bilinear/bicubic/area...) ne' dal backend tensor di
    # torchvision (InterpolationMode.LANCZOS e' solo-PIL). Il riferimento corretto
    # e' PIL.Image.LANCZOS, quindi round-trip tensor->PIL->tensor. E' solo-CPU e
    # piu' lento, ma e' una baseline non-appresa (nessun gradiente, nessun kernel
    # da addestrare). Assume il render RGB (3 canali), come la base dell'upscaler.
    if len(image.shape) == 3:
        image = image.unsqueeze(0)

    device, dtype = image.device, image.dtype
    H, W = original_size  # F.interpolate usa (H, W); PIL.resize vuole (W, H)
    out = []
    for img in image:  # [C, h, w]
        arr = (img.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()  # HWC uint8
        pil = Image.fromarray(arr).resize((W, H), resample=Image.Resampling.LANCZOS)
        t = torch.from_numpy(np.array(pil)).permute(2, 0, 1).to(device=device, dtype=dtype) / 255.0
        out.append(t)
    upscaled = torch.stack(out, dim=0)

    # Rimuoviamo la dimensione batch e torniamo a [C, H, W]
    return upscaled.squeeze(0).clamp(0, 1) # clamp per coerenza con le altre basi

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
    if camera.alpha_mask is not None:
        alpha_mask = camera.alpha_mask.cuda()
        alpha_mask = downscale(alpha_mask, render_pkg["render"].shape[-2:])
        render_pkg["render"] = render_pkg["render"] * alpha_mask

    result = cnn_upscale(render_pkg, model, camera)
    result["depth_map"] = upscale_bicubical(render_pkg["depth"], original_size)
    return result

def cnn_upscale(render_pkg, model, camera=None):
    image = render_pkg["render"].unsqueeze(0)
    result_cnn = model(image)
    image = result_cnn["image"].squeeze(0)
    residual_map = result_cnn["residual_map"].squeeze(0)

    return {"image": image, "depth_map": None, "residual_map": residual_map}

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

### METRICHE ###
from lpipsPyTorch.modules.lpips import LPIPS as _LPIPS

# LPIPS allineata a 3dgs-original / tesi: stessa rete del resto del progetto
# (lpipsPyTorch VGG), con ingressi riportati in [-1,1] tramite *2-1.
lpips_net = _LPIPS(net_type='vgg').cuda().eval()

def compute_metrics(image, gt):
    # image, gt: [3, H, W] in [0,1]. Clamp: il render grezzo puo' sforare [0,1].
    # Metriche identiche a 3dgs-original: PSNR e SSIM dalle funzioni 3DGS ufficiali
    # (utils.image_utils.psnr, utils.loss_utils.ssim con finestra gaussiana 11),
    # LPIPS con lpipsPyTorch VGG e ingressi *2-1.
    image = image.clamp(0.0, 1.0)
    gt = gt.clamp(0.0, 1.0)

    psnr_val = psnr(image, gt).mean()
    ssim_val = ssim(image, gt)
    lpips_val = lpips_net(image.unsqueeze(0) * 2 - 1, gt.unsqueeze(0) * 2 - 1)

    return psnr_val.item(), ssim_val.item(), lpips_val.item()

def affine_corrected_psnr(image, gt):
    # Diagnostico (roadmap punto 3): fit affine per-canale render->GT ai minimi quadrati
    # (a_c*render_c + b_c ~= gt_c), applica, poi PSNR. Confrontato col PSNR grezzo dice quanto
    # del tetto PSNR e' pura esposizione/white-balance per-canale (recuperabile da un affine
    # globale) e quanto e' errore strutturale vero. image, gt: [3,H,W] in [0,1].
    image = image.clamp(0.0, 1.0)
    gt = gt.clamp(0.0, 1.0)
    x = image.reshape(3, -1)
    y = gt.reshape(3, -1)
    xm = x.mean(dim=1, keepdim=True)
    ym = y.mean(dim=1, keepdim=True)
    xc = x - xm
    a = (xc * (y - ym)).sum(dim=1, keepdim=True) / (xc.pow(2).sum(dim=1, keepdim=True) + 1e-8)
    b = ym - a * xm
    corrected = (a * x + b).clamp(0.0, 1.0)
    mse = torch.mean((corrected - y) ** 2)
    return (-10.0 * torch.log10(mse)).item()

# usare questo per farlo fuznionare: python train.py -s data/bicycle/images_8 --eval
def evaluate_dataset(scene, render_func, pipe, background, model, USE_CUSTOM_MODEL, scale_factor, original_size, elapsed=None, analytic_fn=None):
    psnr_list = []
    psnr_aff_list = []
    ssim_list = []
    lpips_list = []

    # tipicamente scene.getTestCameras() nel repo 3DGS
    test_cameras = scene.getTestCameras() 
    print(f"Test Cameras: {test_cameras}")

    for cam in tqdm(test_cameras, desc="Evaluating"):
        gt_image = cam.original_image.cuda()
        
        render_pkg = render_func(cam, scene.gaussians, pipe, background, scale_factor=scale_factor)
        image = render_pkg["render"]
        
        if USE_CUSTOM_MODEL:
            upscale_result = upscale_function(render_pkg, scene.gaussians, cam, scale_factor, original_size, model, None)
            image = upscale_result["image"]
        elif analytic_fn is not None:
            # baseline analitica pura: upscaling del render low-res, nessuna CNN
            image = analytic_fn(image, original_size)

        psnr, ssim, lpips_val = compute_metrics(image, gt_image)

        psnr_list.append(psnr)
        psnr_aff_list.append(affine_corrected_psnr(image, gt_image))
        ssim_list.append(ssim)
        lpips_list.append(lpips_val)

    # FPS: solo forward (render LR + upscale full-res), warm-up 3 + 100 render ripetuti
    # sulle viste di prova, cronometrando il solo forward pass (tesi sez. 6.4 / 3dgs-original).
    fps = 0.0
    n_cams = len(test_cameras)
    if n_cams > 0:
        with torch.no_grad():
            def _gen_frame(cam):
                rp = render_func(cam, scene.gaussians, pipe, background, scale_factor=scale_factor)
                if USE_CUSTOM_MODEL:
                    return upscale_function(rp, scene.gaussians, cam, scale_factor, original_size, model, None)["image"]
                if analytic_fn is not None:
                    return analytic_fn(rp["render"], original_size)
                return rp["render"]
            for i in range(3):
                _gen_frame(test_cameras[i % n_cams])
            torch.cuda.synchronize()
            _t0 = time.perf_counter()
            for i in range(100):
                _gen_frame(test_cameras[i % n_cams])
            torch.cuda.synchronize()
            fps = 100.0 / (time.perf_counter() - _t0)

    time_str = tqdm.format_interval(elapsed) if elapsed is not None else "n/a"
    print("---- Evaluation Results ----")
    print(f"PSNR: {sum(psnr_list)/len(psnr_list):.4f}\nSSIM: {sum(ssim_list)/len(ssim_list):.4f}\nLPIPS: {sum(lpips_list)/len(lpips_list):.4f}\nNG: {scene.gaussians.get_xyz.shape[0]}\nTime: {time_str}\nFPS: {fps:.2f}")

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
        else:
            # separate_sh come in training, per usare lo stesso percorso del rasterizzatore
            image = render_func(cam, scene.gaussians, pipe, background,
                                scale_factor=scale_factor,
                                separate_sh=SPARSE_ADAM_AVAILABLE)["render"]

        psnr, ssim, lpips_val = compute_metrics(image, gt_image)

        psnr_list.append(psnr)
        ssim_list.append(ssim)
        lpips_list.append(lpips_val)

    print("---- Evaluation Results ----")
    print(f"PSNR: {sum(psnr_list)/len(psnr_list):.4f}\nSSIM: {sum(ssim_list)/len(ssim_list):.4f}\nLPIPS: {sum(lpips_list)/len(lpips_list):.4f}")

def evaluate_single_camera(image, gt_image):
    psnr, ssim, lpips_val = compute_metrics(image, gt_image)

    print("---- Evaluation Results ----")
    print(f"PSNR: {psnr:.4f}\nSSIM: {ssim:.4f}\nLPIPS: {lpips_val:.4f}")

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
