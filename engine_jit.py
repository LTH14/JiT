import math
import sys
import os
import shutil

import torch
import numpy as np
import cv2
import wandb

from util.lpips import LPIPS
import util.misc as misc
import util.lr_sched as lr_sched
import torch_fidelity
import copy
from torchmetrics.functional.image import structural_similarity_index_measure


def train_one_epoch(model, model_without_ddp, encoder, data_loader, optimizer, device, epoch, args=None):
    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 20

    optimizer.zero_grad()

    # prof = torch.profiler.profile(
    #     schedule=torch.profiler.schedule(wait=10, warmup=10, active=10),
    #     on_trace_ready=torch.profiler.tensorboard_trace_handler("./logs/debug"),
    #     record_shapes=True,
    #     profile_memory=True,
    #     with_stack=True,
    # )
    # prof.start()

    for data_iter_step, (x, labels) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        # prof.step()
        # per iteration (instead of per epoch) lr scheduler
        lr_sched.adjust_learning_rate(optimizer, data_iter_step / len(data_loader) + epoch, args)

        x = x.to(device, non_blocking=True).to(torch.float32).div_(255)
        if args.use_encoder:
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                with torch.no_grad():
                    latents = encoder(x)
        else:
            latents = None

        # normalize image to [-1, 1]
        x = x * 2.0 - 1.0
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            l2_loss, lpips_loss, freq_loss = model(x, labels, latents)

        loss = l2_loss + args.lpips_weight * lpips_loss + args.freq_weight * freq_loss
        loss_value = loss.item()
        l2_loss_value = l2_loss.item()
        lpips_loss_value = lpips_loss.item()
        freq_loss_value = freq_loss.item()
        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            sys.exit(1)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        torch.cuda.synchronize()

        model_without_ddp.update_ema()

        metric_logger.update(l2_loss=l2_loss_value)
        if args.lpips_weight > 0:
            metric_logger.update(lpips_loss=lpips_loss_value)
        if args.freq_weight > 0:
            metric_logger.update(freq_loss=freq_loss_value)
        lr = optimizer.param_groups[0]["lr"]
        metric_logger.update(lr=lr)

        l2_loss_value_reduce = misc.all_reduce_mean(l2_loss_value)
        lpips_loss_value_reduce = misc.all_reduce_mean(lpips_loss_value) if args.lpips_weight > 0 else None
        freq_loss_value_reduce = misc.all_reduce_mean(freq_loss_value) if args.freq_weight > 0 else None

        if misc.is_main_process() and data_iter_step % args.log_freq == 0:
            step = int((data_iter_step / len(data_loader) + epoch) * 1000)
            log_dict = {'train_loss': l2_loss_value_reduce, 'lr': lr}
            if lpips_loss_value_reduce is not None:
                log_dict['lpips_loss'] = lpips_loss_value_reduce
            if freq_loss_value_reduce is not None:
                log_dict['freq_loss'] = freq_loss_value_reduce
            wandb.log(log_dict, step=step)


def evaluate(model_without_ddp, encoder, data_loader_eval, args, epoch):

    model_without_ddp.eval()
    world_size = misc.get_world_size()
    local_rank = misc.get_rank()
    device = torch.device('cuda')

    # Construct the folder name for saving reconstructed images
    save_folder = os.path.join(
        args.output_dir,
        "recon-{}-steps{}-cfg{}-interval{}-{}-epoch{}-res{}".format(
            model_without_ddp.method, model_without_ddp.steps, model_without_ddp.cfg_scale,
            model_without_ddp.cfg_interval[0], model_without_ddp.cfg_interval[1], epoch, args.img_size
        )
    )
    print("Save to:", save_folder)
    if misc.get_rank() == 0:
        os.makedirs(save_folder, exist_ok=True)

    # switch to ema params, hard-coded to be the first one
    model_state_dict = copy.deepcopy(model_without_ddp.state_dict())
    ema_state_dict = copy.deepcopy(model_without_ddp.state_dict())
    for i, (name, _value) in enumerate(model_without_ddp.named_parameters()):
        assert name in ema_state_dict
        ema_state_dict[name] = model_without_ddp.ema_params1[i]
    print("Switch to ema")
    model_without_ddp.load_state_dict(ema_state_dict)

    # Initialize metrics
    lpips_fn = LPIPS().to(device).eval()

    # Store per-sample metrics (not batch means)
    psnr_values = []
    lpips_values = []
    ssim_values = []
    sample_count = 0

    # For visualization: collect a few samples on rank 0
    num_vis_samples = 8
    vis_originals = []
    vis_recons = []

    # Track global image index for distributed saving
    local_img_count = 0  # images processed by this GPU so far

    torch.distributed.barrier()

    for batch_idx, (images, labels) in enumerate(data_loader_eval):

        print("Reconstruction step {}/{}".format(batch_idx, len(data_loader_eval)))

        images = images.cuda().float() / 255.0  # [0, 1]
        labels = labels.cuda()

        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            if args.use_encoder:
                latents = encoder(images)  # encoder expects [0, 1]
            else:
                latents = None
            recon_images = model_without_ddp.generate(labels, latents)  # returns [-1, 1]

        # convert recon to [0, 1] for consistent metric computation
        recon_01 = (recon_images.float() + 1) / 2  # [-1, 1] -> [0, 1]
        recon_01 = recon_01.clamp(0, 1)

        # compute PSNR on [0, 1] range (per-sample, not batch mean)
        mse = ((images - recon_01) ** 2).mean(dim=(1, 2, 3))
        psnr = 10 * torch.log10(1.0 / mse.clamp(min=1e-10))  # per-sample PSNR
        psnr_values.append(psnr)

        # compute LPIPS (expects [-1, 1] range)
        images_lpips = images * 2 - 1  # [0, 1] -> [-1, 1]
        recon_lpips = recon_01 * 2 - 1  # [0, 1] -> [-1, 1]
        with torch.no_grad():
            lpips_val = lpips_fn(images_lpips, recon_lpips).squeeze()  # per-sample LPIPS
        lpips_values.append(lpips_val)

        # compute SSIM on [0, 1] range (per-sample)
        ssim_val = structural_similarity_index_measure(
            preds=recon_01, target=images, data_range=1.0, reduction="none"
        )
        ssim_values.append(ssim_val)

        sample_count += images.size(0)

        # collect visualization samples (only on rank 0)
        if local_rank == 0:
            n_collected = sum(t.size(0) for t in vis_originals)
            if n_collected < num_vis_samples:
                n_to_add = min(num_vis_samples - n_collected, images.size(0))
                vis_originals.append(images[:n_to_add].detach().cpu())
                vis_recons.append(recon_01[:n_to_add].detach().cpu())

        # denormalize for saving [0, 1]
        recon_save = recon_01.detach().cpu()

        # distributed save images: DistributedSampler interleaves indices
        # GPU 0 gets indices 0, 2, 4, ... and GPU 1 gets indices 1, 3, 5, ...
        # So global_img_id = local_img_count * world_size + local_rank
        for b_id in range(recon_save.size(0)):
            img_id = (local_img_count + b_id) * world_size + local_rank
            if img_id >= args.num_images:
                break
            recon_img = np.round(np.clip(recon_save[b_id].numpy().transpose([1, 2, 0]) * 255, 0, 255))
            recon_img = recon_img.astype(np.uint8)[:, :, ::-1]
            cv2.imwrite(os.path.join(save_folder, '{}.png'.format(str(img_id).zfill(5))), recon_img)
        local_img_count += recon_save.size(0)

    torch.distributed.barrier()

    # back to no ema
    print("Switch back from ema")
    model_without_ddp.load_state_dict(model_state_dict)

    # aggregate metrics correctly: concat all per-sample values, then mean
    psnr_all = torch.cat(psnr_values)
    lpips_all = torch.cat(lpips_values)
    ssim_all = torch.cat(ssim_values)

    # compute sum and count for proper weighted average across GPUs
    psnr_sum = psnr_all.sum()
    lpips_sum = lpips_all.sum()
    ssim_sum = ssim_all.sum()
    count_tensor = torch.tensor(sample_count, device=device, dtype=torch.float32)

    torch.distributed.all_reduce(psnr_sum, op=torch.distributed.ReduceOp.SUM)
    torch.distributed.all_reduce(lpips_sum, op=torch.distributed.ReduceOp.SUM)
    torch.distributed.all_reduce(ssim_sum, op=torch.distributed.ReduceOp.SUM)
    torch.distributed.all_reduce(count_tensor, op=torch.distributed.ReduceOp.SUM)

    avg_psnr = (psnr_sum / count_tensor).item()
    avg_lpips = (lpips_sum / count_tensor).item()
    avg_ssim = (ssim_sum / count_tensor).item()

    # compute FID (only on main process)
    if misc.is_main_process():
        metrics_dict = torch_fidelity.calculate_metrics(
            input1=save_folder, input2=args.ref_data_path,
            cuda=True, isc=False, fid=True, kid=False, prc=False, verbose=False,
        )
        fid = metrics_dict['frechet_inception_distance']

        if not args.evaluate_gen:
            # create visualization: original vs reconstructed side by side
            vis_images = []
            if vis_originals and vis_recons:
                orig_cat = torch.cat(vis_originals, dim=0)[:num_vis_samples]
                recon_cat = torch.cat(vis_recons, dim=0)[:num_vis_samples]
                for i in range(orig_cat.size(0)):
                    # convert to numpy HWC uint8
                    orig_np = (orig_cat[i].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                    recon_np = (recon_cat[i].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                    # concatenate side by side (original | reconstructed)
                    concat_img = np.concatenate([orig_np, recon_np], axis=1)
                    vis_images.append(wandb.Image(concat_img, caption=f"Sample {i}: Original | Recon"))

            wandb.log({
                'recon_fid': fid,
                'recon_psnr': avg_psnr,
                'recon_lpips': avg_lpips,
                'recon_ssim': avg_ssim,
                'recon_samples': vis_images,
                'epoch': epoch
            })
            shutil.rmtree(save_folder)
            
        print("FID: {:.4f}, PSNR: {:.2f} dB, LPIPS: {:.4f}, SSIM: {:.4f}".format(fid, avg_psnr, avg_lpips, avg_ssim))
        

    torch.distributed.barrier()
