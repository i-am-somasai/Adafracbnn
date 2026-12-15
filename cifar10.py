from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import torch
import torchvision
import torchvision.transforms as transforms
import torch.nn as nn
# import torch.nn.functional as F
import torch.optim as optim
import utils.utils as util
import utils.quantization as q
import utils.metrics as metrics_util
from utils.hls_cost import (
    format_hls_tile_cost_table,
    get_per_tile_cost_vector,
    solve_tile_knapsack_dp,
)

import numpy as np
import os, time, sys
import copy
import argparse

#########################
# supported model candidates
candidates = [
    'binput-pg',
    'adaptive-pg',      # Adaptive PG (Ada-FracBNN)
    'adaptive-pg-kd',   # Adaptive PG with Knowledge Distillation
]
#########################


#----------------------------
# Argument parser.
#----------------------------
parser = argparse.ArgumentParser(description='PyTorch CIFAR-10 Training')
parser.add_argument('--model_id', '-id', type=int, default=0)
parser.add_argument('--gtarget', '-g', type=float, default=0.0)
parser.add_argument('--init_lr', '-lr', type=float, default=1e-3)
parser.add_argument('--batch_size', '-b', type=int, default=128)
parser.add_argument('--num_epoch', '-e', type=int, default=250)
parser.add_argument('--weight_decay', '-wd', type=float, default=1e-5)
parser.add_argument('--last_epoch', '-last', type=int, default=-1)
parser.add_argument('--finetune', '-f', action='store_true', help='finetune the model')
parser.add_argument('--save', '-s', action='store_true', help='save the model')
parser.add_argument('--test', '-t', action='store_true', help='test only')
parser.add_argument('--resume', '-r', type=str, default=None,
                    help='path of the model checkpoint for resuming training')
parser.add_argument('--data_dir', '-d', type=str, default='/tmp/cifar10_data',
                    help='path to the dataset directory')
parser.add_argument('--which_gpus', '-gpu', type=str, default='0', help='which gpus to use')
parser.add_argument('--target_sparsity', '-ts', type=float, default=0.15,
                    help='target sparsity for adaptive PG (0.1-0.2)')
parser.add_argument('--sparsity_weight', '-sw', type=float, default=1.0,
                    help='weight for global STE budget regularization loss (default: 1.0)')
parser.add_argument('--kd_temperature', '-temp', type=float, default=4.0,
                    help='temperature for knowledge distillation')
parser.add_argument('--kd_alpha', '-alpha', type=float, default=0.7,
                    help='alpha for knowledge distillation loss weighting')
parser.add_argument('--teacher_path', '-tp', type=str, default=None,
                    help='path to pretrained teacher model')
parser.add_argument('--entropy_weight', '-ew', type=float, default=0.05,
                    help='weight for tempered gate entropy regularization (default: 0.05)')
parser.add_argument('--gate_lr', '-glr', type=float, default=0.02,
                    help='learning rate for adaptive gate_logits with weight_decay=0 (default: 0.02)')
parser.add_argument('--results_json', type=str, default=None,
                    help='optional path to write final-epoch results JSON')
parser.add_argument('--save_dir', type=str, default='save_CIFAR10_model',
                    help='directory for saving and loading model/state checkpoints (default: save_CIFAR10_model)')
parser.add_argument('--pg_kd', action='store_true',
                    help='enable PG-only feature KD on upgraded channels')
parser.add_argument('--pg_kd_weight', type=float, default=0.5,
                    help='weight for PG-only feature KD loss (feature MSE)')
parser.add_argument('--seed', type=int, default=None,
                    help='random seed for reproducibility')
parser.add_argument('--max_batches', type=int, default=None,
                    help='cap batches per epoch (for smoke tests only)')
parser.add_argument('--tile_gates', action='store_true',
                    help='use one learnable gate logit per 16-channel tile (42 total)')
parser.add_argument('--tile_gate_init', type=float, default=None,
                    help='optional initial constant logit value for --tile_gates (default: randn*0.1)')
parser.add_argument('--budget_mode', type=str, default='channels',
                    choices=['channels', 'cycles'],
                    help='gate budget regularization mode: channels or cycles')
parser.add_argument('--target_active_cycles', type=float, default=None,
                    help='target active fraction of gated LSB cycles (required for --budget_mode=cycles)')
parser.add_argument('--tile_freeze_frac', type=float, default=None,
                    help='optional fraction F (0 < F < 1) of epochs before DP projection and tile gate freeze')
parser.add_argument('--tile_ema_decay', type=float, default=0.8,
                    help='EMA decay factor in [0, 1) for pre-freeze tile gate probabilities (default: 0.8)')

args = parser.parse_args()

if args.budget_mode == 'cycles' and args.target_active_cycles is None:
    raise ValueError("--target_active_cycles is required when --budget_mode='cycles'")
if not (0.0 <= args.tile_ema_decay < 1.0):
    raise ValueError(f"--tile_ema_decay must be in [0.0, 1.0), got {args.tile_ema_decay}")
if args.tile_freeze_frac is not None:
    if not (0.0 < args.tile_freeze_frac < 1.0):
        raise ValueError(f"--tile_freeze_frac must satisfy 0 < F < 1, got {args.tile_freeze_frac}")
    if not (args.tile_gates and args.budget_mode == 'cycles'):
        raise ValueError("--tile_freeze_frac requires --tile_gates and --budget_mode='cycles'")

# Validate model_id
if args.model_id < 0 or args.model_id >= len(candidates):
    raise ValueError(f"Invalid model_id={args.model_id}. Must be in range [0, {len(candidates)-1}]. "
                     f"Available models: {', '.join([f'{i}={c}' for i, c in enumerate(candidates)])}")

_ARCH = candidates[args.model_id]
# All our models use binary input encoder, so need drop_last=True
drop_last = True if ('binput' in _ARCH or 'adaptive' in _ARCH) else False


#----------------------------
# Load the CIFAR-10 dataset.
#----------------------------
def load_cifar10():
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
    transform_train_list = [
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, 4),
        transforms.ToTensor(),
    ]
    transform_test_list = [transforms.ToTensor()]

    # Don't normalize for models with binary input encoder (binput and adaptive-pg)
    if 'binput' not in _ARCH and 'adaptive' not in _ARCH:
        transform_train_list.append(normalize)
        transform_test_list.append(normalize)
        print("Using normalized inputs (ImageNet stats) for data preprocessing")
    else:
        print("Using raw [0,1] inputs for binary input encoder (no normalization)")

    transform_train = transforms.Compose(transform_train_list)
    transform_test = transforms.Compose(transform_test_list)

    # pin_memory=True makes transferring data from host to GPU faster
    loader_kwargs = {}
    if args.seed is not None:
        g = torch.Generator()
        g.manual_seed(args.seed)
        loader_kwargs['generator'] = g
        loader_kwargs['worker_init_fn'] = util.seed_worker

    trainset = torchvision.datasets.CIFAR10(root=args.data_dir, train=True,
                                            download=True, transform=transform_train)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=args.batch_size,
                                              shuffle=True, num_workers=2,
                                              pin_memory=True, drop_last=drop_last,
                                              **loader_kwargs)

    testset = torchvision.datasets.CIFAR10(root=args.data_dir, train=False,
                                           download=True, transform=transform_test)
    testloader = torch.utils.data.DataLoader(testset, batch_size=args.batch_size,
                                             shuffle=False, num_workers=2,
                                             pin_memory=True, drop_last=drop_last)

    classes = ('plane', 'car', 'bird', 'cat',
               'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

    return trainloader, testloader, classes


#----------------------------
# Define the model.
#----------------------------
def generate_model(model_arch):
    import model.fracbnn_cifar10 as m
    num_gpus = max(1, torch.cuda.device_count())

    if 'binput-pg' == model_arch:
        return m.resnet20(batch_size=args.batch_size, num_gpus=num_gpus)
    elif 'adaptive-pg' in model_arch:
        if args.budget_mode == 'cycles':
            print(format_hls_tile_cost_table())
        return m.resnet20(
            batch_size=args.batch_size,
            num_gpus=num_gpus,
            adaptive_pg=True,
            target_sparsity=args.target_sparsity,
            tile_gates=args.tile_gates,
            tile_gate_init=args.tile_gate_init,
            budget_mode=args.budget_mode,
            target_active_cycles=args.target_active_cycles,
        )
    else:
        raise NotImplementedError("Model architecture is not supported.")

def generate_teacher_model():
    """Generate teacher model for knowledge distillation"""
    import model.fracbnn_cifar10 as m
    return m.fp_resnet20(num_classes=10)


#----------------------------
# Train the network.
#----------------------------
def unwrap_model(net):
    return net.module if isinstance(net, nn.DataParallel) else net


def build_optimizer(net, base_lr, weight_decay, gate_lr):
    gate_params = []
    other_params = []
    for name, param in net.named_parameters():
        if not param.requires_grad:
            continue
        if 'gate_logits' in name:
            gate_params.append(param)
        else:
            other_params.append(param)
    param_groups = [{'params': other_params, 'lr': base_lr, 'weight_decay': weight_decay}]
    if gate_params:
        param_groups.append({'params': gate_params, 'lr': gate_lr, 'weight_decay': 0.0})
    return optim.Adam(param_groups)


def train_model(trainloader, testloader, net,
                optimizer, scheduler, start_epoch, device, teacher_net=None,
                init_best_acc=0.0, epoch_history=None,
                resume_ckpt=None, freeze_info_out=None):
    # define the loss function
    criterion = (nn.CrossEntropyLoss().cuda()
                 if torch.cuda.is_available() else nn.CrossEntropyLoss())
    
    # Knowledge distillation setup
    use_kd = teacher_net is not None and 'kd' in _ARCH
    normalize_teacher_inputs = False
    if use_kd:
        import utils.quantization as q
        kd_criterion = q.KnowledgeDistillationLoss(
            temperature=args.kd_temperature, 
            alpha=args.kd_alpha
        ).to(device)
        teacher_net.eval()  # Teacher always in eval mode
        print(f"Using Knowledge Distillation with T={args.kd_temperature}, alpha={args.kd_alpha}")
        
        # Pre-compute normalization tensors for teacher (if student uses binary input)
        if 'adaptive' in _ARCH or 'binput' in _ARCH:
            normalize_teacher_inputs = True
            normalize_mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
            normalize_std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)
            print("Teacher will receive normalized inputs, student receives raw [0,1] inputs")

    # PG-only KD feature hooks (student and teacher) when enabled
    use_pg_kd = bool(args.pg_kd)
    student_feats = {}
    teacher_feats = {}
    student_handles = []
    teacher_handles = []

    def register_pg_feature_hooks(model, is_teacher=False):
        feats = teacher_feats if is_teacher else student_feats
        handles = teacher_handles if is_teacher else student_handles

        def make_hook(name):
            def hook(module, inp, out):
                feats[name] = out.detach() if is_teacher else out
            return hook

        for name, module in model.named_modules():
            if isinstance(module, q.PGBinaryConv2d) and getattr(module, 'adaptive_pg', False):
                handles.append(module.register_forward_hook(make_hook(name)))

    if use_pg_kd and teacher_net is not None:
        import utils.quantization as q
        register_pg_feature_hooks(net, is_teacher=False)
        register_pg_feature_hooks(teacher_net, is_teacher=True)
        print("Enabled PG-only feature KD with hooks on adaptive PG layers.")

    best_acc = init_best_acc
    best_model = copy.deepcopy(net.state_dict())

    base_net = unwrap_model(net)

    freeze_enabled = (args.tile_freeze_frac is not None)
    freeze_epoch = int(args.tile_freeze_frac * args.num_epoch) if freeze_enabled else None
    tile_ema = None
    pre_freeze_cyc_history = []
    tiles_frozen = False
    active_sparsity_weight = args.sparsity_weight
    active_entropy_weight = args.entropy_weight

    if freeze_enabled and isinstance(resume_ckpt, dict):
        if resume_ckpt.get('tile_ema') is not None:
            tile_ema = [float(x) for x in resume_ckpt['tile_ema']]
        if resume_ckpt.get('pre_freeze_cycle_history') is not None:
            pre_freeze_cyc_history = [float(x) for x in resume_ckpt['pre_freeze_cycle_history']]
        tiles_frozen = bool(resume_ckpt.get('tile_frozen', False))

    if freeze_enabled and start_epoch >= freeze_epoch:
        resumed_chosen = metrics_util.apply_tile_gate_freeze(base_net, active_mask=None)
        tiles_frozen = True
        active_sparsity_weight = 0.0
        active_entropy_weight = 0.0
        print(
            f"TILE FREEZE RESUME (start_epoch={start_epoch} >= E_f={freeze_epoch}): "
            f"re-applied +/-{int(metrics_util.TILE_FREEZE_LOGIT_SAT)} freeze from logit signs "
            f"(active_tiles={len(resumed_chosen)}/42, sparsity/entropy weights set to 0)"
        )

    if 'adaptive-pg' in _ARCH:
        init_metrics = metrics_util.compute_adaptive_gate_metrics(net)
        if init_metrics and 'cycle_active_fraction' in init_metrics:
            print(
                f"Initial epoch 0 gate state: "
                f"cycle_active_fraction={init_metrics['cycle_active_fraction']:.4f} "
                f"({init_metrics['active_lsb_cycles']}/{init_metrics['total_lsb_cycles']}), "
                f"channel_fraction={init_metrics['overall_2bit_fraction']:.4f}, "
                f"off_tiles={init_metrics['off_16ch_tiles']}/{init_metrics['total_16ch_tiles']}, "
                f"undecided={init_metrics['undecided_gate_fraction'] * 100:.2f}%"
            )

    for epoch in range(start_epoch, args.num_epoch):  # loop over the dataset multiple times

        # Set temperature at the start of the epoch (epoch 0 starts at T=5.0)
        if 'adaptive-pg' in _ARCH and hasattr(base_net, 'set_temperature'):
            denom = max(args.num_epoch - 1, 1)
            temp = 5.0 - 4.0 * (epoch / denom)
            temp = max(temp, 1.0)
            base_net.set_temperature(temp)

        if freeze_enabled and not tiles_frozen and epoch == freeze_epoch:
            curr_probs, inst_hard = metrics_util.collect_tile_gate_probs_and_hard(base_net)
            if tile_ema is None:
                tile_ema = list(curr_probs)
            tile_costs = get_per_tile_cost_vector()
            total_cost = sum(tile_costs)
            max_budget = float(args.target_active_cycles) * float(total_cost)
            chosen_indices, proj_cost, dp_obj = solve_tile_knapsack_dp(
                tile_ema, tile_costs, max_budget
            )
            chosen_set = set(chosen_indices)
            active_mask = [i in chosen_set for i in range(len(tile_costs))]
            diff_count = sum(1 for a, b in zip(active_mask, inst_hard) if bool(a) != bool(b))
            metrics_util.apply_tile_gate_freeze(base_net, active_mask=active_mask)
            tiles_frozen = True
            active_sparsity_weight = 0.0
            active_entropy_weight = 0.0
            proj_cyc_frac = proj_cost / float(total_cost)
            ema_str = "[" + ",".join(f"{v:.3f}" for v in tile_ema) + "]"
            print(
                f"TILE FREEZE (epoch {epoch + 1}, E_f={freeze_epoch}): "
                f"chosen_tiles={chosen_indices} ({len(chosen_indices)}/{len(tile_costs)}), "
                f"projected_cycle_active={proj_cyc_frac:.4f} ({proj_cost}/{total_cost}), "
                f"dp_objective={dp_obj:.4f}, "
                f"instant_hard_diff={diff_count}/{len(tile_costs)}, "
                f"ema={ema_str}"
            )

        # set printing functions
        batch_time = util.AverageMeter('Time/batch', ':.2f')
        losses = util.AverageMeter('Loss', ':6.2f')
        top1 = util.AverageMeter('Acc', ':6.2f')
        progress = util.ProgressMeter(
            len(trainloader),
            [losses, top1, batch_time],
            prefix="Epoch: [{}]".format(epoch + 1)
        )

        # switch the model to the training mode
        net.train()

        if len(optimizer.param_groups) > 1:
            print('current learning rate = {} (gate_lr = {})'.format(
                optimizer.param_groups[0]['lr'], optimizer.param_groups[1]['lr']))
        else:
            print('current learning rate = {}'.format(optimizer.param_groups[0]['lr']))

        # each epoch
        end = time.time()
        for i, data in enumerate(trainloader, 0):
            if args.max_batches is not None and i >= args.max_batches:
                break
            # get the inputs; data is a list of [inputs, labels]
            inputs, labels = data[0].to(device), data[1].to(device)

            # zero the parameter gradients
            optimizer.zero_grad()

            # forward + backward + optimize
            outputs = net(inputs)
            
            # Base loss computation
            if use_kd:
                # Knowledge distillation loss
                with torch.no_grad():
                    if normalize_teacher_inputs:
                        # Teacher needs normalized inputs, student uses raw [0,1] inputs
                        teacher_inputs = (inputs - normalize_mean) / normalize_std
                    else:
                        teacher_inputs = inputs
                    teacher_outputs = teacher_net(teacher_inputs)
                loss = kd_criterion(outputs, teacher_outputs, labels)
            else:
                # Standard cross-entropy loss
                loss = criterion(outputs, labels)
            
            # Add regularization losses
            if 'pg' in _ARCH:
                # Original PG regularization
                for name, param in net.named_parameters():
                    if 'threshold' in name:
                        loss += (0.00001 * 0.5 *
                                 torch.norm(param - args.gtarget) *
                                 torch.norm(param - args.gtarget))
                
                # Adaptive PG sparsity regularization
                if 'adaptive-pg' in _ARCH and hasattr(base_net, 'get_sparsity_loss') and active_sparsity_weight > 0.0:
                    sparsity_loss = base_net.get_sparsity_loss()
                    loss += active_sparsity_weight * sparsity_loss

                # Gate entropy regularizer (encourage crisper 0/1 gates)
                if 'adaptive-pg' in _ARCH and hasattr(base_net, 'get_entropy_loss') and active_entropy_weight > 0.0:
                    entropy_loss = base_net.get_entropy_loss()
                    loss += active_entropy_weight * entropy_loss

                # PG-only feature KD (feature MSE on upgraded channels only)
                if use_pg_kd and teacher_net is not None and student_feats and teacher_feats:
                    pg_kd_loss = 0.0
                    count = 0
                    for name, s_feat in student_feats.items():
                        if name in teacher_feats:
                            t_feat = teacher_feats[name]
                            # Resize teacher feats if DataParallel wraps
                            if t_feat.size() != s_feat.size():
                                # Best-effort: center crop or interpolate spatial dims
                                _, _, h, w = s_feat.size()
                                t_feat = torch.nn.functional.interpolate(t_feat, size=(h, w), mode='bilinear', align_corners=False)
                            # Build channel mask from current module's hard gates
                            module = dict(net.named_modules())[name]
                            if hasattr(module, 'get_hard_gates'):
                                hard = module.get_hard_gates()
                                if hard is not None:
                                    mask = hard.view(1, -1, 1, 1).to(s_feat.device)
                                    # MSE only on upgraded channels
                                    diff = (s_feat - t_feat) * mask
                                    pg_kd_loss = pg_kd_loss + torch.mean(diff * diff)
                                    count += 1
                    if count > 0:
                        loss += args.pg_kd_weight * (pg_kd_loss / count)
            
            loss.backward()
            optimizer.step()

            # measure accuracy and record loss
            _, batch_predicted = torch.max(outputs.data, 1)
            batch_accu = 100.0 * (batch_predicted == labels).sum().item() / labels.size(0)
            losses.update(loss.item(), labels.size(0))
            top1.update(batch_accu, labels.size(0))

            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

            if i % 100 == 99:
                # print statistics every 100 mini-batches each epoch
                progress.display(i)  # i = batch id in the epoch

        print('Epoch [{}] Train Loss: {:.6f}, Train Acc: {:.2f}%'.format(
            epoch + 1, losses.avg, top1.avg))

        # update the learning rate
        scheduler.step()
        
        # print test accuracy every few epochs
        if epoch % 1 == 0:
            print('epoch {}'.format(epoch + 1))
            epoch_acc = test_accu(testloader, net, device)
            if 'pg' in _ARCH:
                sparsity(testloader, net, device)
            
            # Report adaptive PG gate statistics
            ep_metrics = metrics_util.compute_adaptive_gate_metrics(net) if 'adaptive-pg' in _ARCH else {}
            if ep_metrics:
                cyc_frac = ep_metrics.get('cycle_active_fraction')
                ch_frac = ep_metrics['overall_2bit_fraction']
                off_t = ep_metrics['off_16ch_tiles']
                tot_t = ep_metrics['total_16ch_tiles']
                undec_pct = ep_metrics['undecided_gate_fraction'] * 100.0
                if cyc_frac is not None:
                    print(
                        f'Average 2-bit fraction: {ch_frac:.3f} (target: {args.target_sparsity:.3f}) | '
                        f'Epoch [{epoch + 1}] cycle_active={cyc_frac:.4f}, channel_frac={ch_frac:.4f}, '
                        f'off_tiles={off_t}/{tot_t}, undecided={undec_pct:.2f}%'
                    )
                else:
                    print(f'Average 2-bit fraction: {ch_frac:.3f} (target: {args.target_sparsity:.3f})')
                if freeze_enabled and epoch < freeze_epoch:
                    curr_probs, _ = metrics_util.collect_tile_gate_probs_and_hard(base_net)
                    if tile_ema is None:
                        tile_ema = list(curr_probs)
                    else:
                        d = float(args.tile_ema_decay)
                        tile_ema = [d * e + (1.0 - d) * p for e, p in zip(tile_ema, curr_probs)]
                    if cyc_frac is not None:
                        pre_freeze_cyc_history.append(float(cyc_frac))
                if epoch_history is not None:
                    epoch_history.append({
                        'epoch': epoch + 1,
                        'train_loss': float(losses.avg),
                        'train_acc': float(top1.avg),
                        'test_acc': float(epoch_acc),
                        'cycle_active_fraction': cyc_frac,
                        'channel_fraction': float(ch_frac),
                        'off_16ch_tiles': int(off_t),
                        'total_16ch_tiles': int(tot_t),
                        'undecided_pct': float(undec_pct),
                        'active_lsb_cycles': ep_metrics.get('active_lsb_cycles'),
                        'total_lsb_cycles': ep_metrics.get('total_lsb_cycles'),
                    })
            
            if epoch_acc >= best_acc:
                best_acc = epoch_acc
                best_model = copy.deepcopy(net.state_dict())
            print("The best test accuracy so far: {:.1f}".format(best_acc))

            # save final-epoch model and resumable states every 10 epochs and at the final epoch
            if args.save and ((epoch + 1) % 10 == 0 or (epoch + 1) == args.num_epoch):
                print("Saving the trained model and states (epoch {}).".format(epoch + 1))
                this_file_path = os.path.dirname(os.path.abspath(__file__))
                save_folder = args.save_dir if os.path.isabs(args.save_dir) else os.path.join(this_file_path, args.save_dir)
                suffix = _ARCH + '-finetune' if args.finetune else _ARCH
                util.save_models(net.state_dict(), save_folder, suffix=suffix)
                states = {
                    'epoch': epoch + 1,
                    'model_state_dict': net.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'best_acc': best_acc,
                }
                if freeze_enabled:
                    states['tile_ema'] = tile_ema
                    states['tile_frozen'] = tiles_frozen
                    states['freeze_epoch'] = freeze_epoch
                    states['pre_freeze_cycle_history'] = pre_freeze_cyc_history
                util.save_states(states, save_folder, suffix=suffix)

    if freeze_enabled and freeze_info_out is not None:
        freeze_info_out['freeze_epoch'] = freeze_epoch
        freeze_info_out['pre_freeze_cycle_active_mean_last5'] = (
            float(np.mean(pre_freeze_cyc_history[-5:])) if pre_freeze_cyc_history else None
        )

    print('Finished Training')
    return best_acc


#----------------------------
# Test accuracy.
#----------------------------
def test_accu(testloader, net, device, return_total=False):
    correct = 0
    total = 0
    # switch the model to the evaluation mode
    net.eval()
    with torch.no_grad():
        for i, data in enumerate(testloader):
            if args.max_batches is not None and i >= args.max_batches:
                break
            images, labels = data[0].to(device), data[1].to(device)
            outputs = net(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100.0 * correct / total
    print('Accuracy of the network on the 10000 test images: %.1f %%' % accuracy)
    if return_total:
        return accuracy, total
    return accuracy


#----------------------------
# Report sparsity in PG  (robust to 1-D / 2-D shapes)
#----------------------------
def sparsity(testloader, net, device):
    """
    Collects per-layer PG counters (num_out, num_high) after each forward pass
    and accumulates them as scalar totals. This avoids NumPy broadcasting issues
    when layers report lists, 1-D arrays, or 2-D arrays.
    """
    def collect_pg_counters():
        outs, highs = [], []
        def grab(m):
            if isinstance(m, q.PGBinaryConv2d):
                # Convert whatever we get to numpy arrays, then sum later.
                outs.append(np.asarray(getattr(m, 'num_out', 0)))
                highs.append(np.asarray(getattr(m, 'num_high', 0)))
        net.apply(grab)
        return outs, highs

    net.eval()
    total_out = 0.0
    total_high = 0.0
    with torch.no_grad():
        for i, data in enumerate(testloader):
            if args.max_batches is not None and i >= args.max_batches:
                break
            images, labels = data[0].to(device), data[1].to(device)
            _ = net(images)  # forward to populate counters
            outs, highs = collect_pg_counters()
            if outs:
                total_out += float(np.sum(outs))
            if highs:
                total_high += float(np.sum(highs))

    sparsity_pct = 100.0 - (total_high / total_out) * 100.0 if total_out > 0 else 0.0
    print('Sparsity of the update phase: %.1f %%' % sparsity_pct)
    return sparsity_pct


#----------------------------
# Remove the saved placeholder
#----------------------------
def remove_placeholder(state_dict):
    from collections import OrderedDict
    temp_state_dict = OrderedDict()
    for key, value in state_dict.items():
        if 'encoder.placeholder' in key:
            pass
        else:
            temp_state_dict[key] = value
    return temp_state_dict


#----------------------------
# Metrics and Analysis
#----------------------------
def analyze_adaptive_pg_metrics(net, testloader, device):
    """Analyze and report metrics for Adaptive PG model"""
    base_net = unwrap_model(net)
    if not ('adaptive-pg' in _ARCH and hasattr(base_net, 'get_gate_statistics')):
        return
    
    print("\n" + "="*50)
    print("ADAPTIVE PG (Ada-FracBNN) ANALYSIS")
    print("="*50)
    
    # Gate statistics
    gate_stats = base_net.get_gate_statistics()
    if gate_stats:
        print("\nGate Statistics per Layer:")
        total_active = 0
        total_channels = 0
        
        for stats in gate_stats:
            layer_name = stats['layer_name']
            active_frac = stats['active_fraction']
            gate_mean = stats['gate_mean']
            gate_std = stats['gate_std']
            
            print(f"  {layer_name}: 2-bit fraction={active_frac:.3f}, "
                  f"gate_mean={gate_mean:.3f}, gate_std={gate_std:.3f}")
            
            channels = stats['num_channels']
            total_active += active_frac * channels
            total_channels += channels
        
        overall_frac = total_active / total_channels if total_channels > 0 else 0
        print(f"\nOverall 2-bit fraction: {overall_frac:.3f}")
        print(f"Target sparsity: {args.target_sparsity:.3f}")
        print(f"Sparsity achieved: {1.0 - overall_frac:.3f}")
    
    # Compute rough FLOP estimates
    print(f"\nCompute Analysis (rough estimates):")
    print(f"  Standard BNN (1-bit): ~100% 1-bit operations")
    print(f"  Ada-FracBNN: ~{(1.0-overall_frac)*100:.1f}% 1-bit, ~{overall_frac*100:.1f}% 2-bit operations")
    print(f"  Compute overhead: ~{overall_frac*100:.1f}% increase in effective operations")


#----------------------------
# Main function.
#----------------------------
def main():
    util.set_seed(args.seed)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.which_gpus
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Available GPUs: {}".format(torch.cuda.device_count()))

    print("Create {} model.".format(_ARCH))
    net = generate_model(_ARCH)

    if torch.cuda.device_count() > 1:
        # dim = 0 [30, xxx] -> [10, ...], [10, ...], [10, ...] on 3 GPUs
        print("Activate multi GPU support.")
        net = nn.DataParallel(net)
    net.to(device)
    
    # Initialize teacher model for knowledge distillation
    teacher_net = None
    if 'kd' in _ARCH:
        print("Loading teacher model for knowledge distillation...")
        if not args.teacher_path or not os.path.exists(args.teacher_path):
            raise FileNotFoundError(
                f"Pretrained teacher required for '{_ARCH}', but --teacher_path "
                f"'{args.teacher_path}' is missing or does not exist. "
                "Train the teacher first with train_teacher.py and pass -tp <path>."
            )
        teacher_net = generate_teacher_model()
        print(f"Loading pretrained teacher from {args.teacher_path}")
        loaded_teacher = torch.load(args.teacher_path, map_location='cpu', weights_only=False)
        teacher_state = util.extract_model_state_dict(loaded_teacher, is_data_parallel=False)
        teacher_net.load_state_dict(teacher_state, strict=True)
        print("✓ Successfully loaded pretrained teacher weights (strict=True)")

        if torch.cuda.device_count() > 1:
            teacher_net = nn.DataParallel(teacher_net)
        teacher_net.to(device)

    #------------------
    # Load model params
    #------------------
    resume_ckpt = None
    if args.resume is not None:
        model_path = args.resume
        if not os.path.exists(model_path):
            this_file_path = os.path.dirname(os.path.abspath(__file__))
            save_folder = args.save_dir if os.path.isabs(args.save_dir) else os.path.join(this_file_path, args.save_dir)
            candidate_path = os.path.join(save_folder, model_path)
            if os.path.exists(candidate_path):
                model_path = candidate_path
        if os.path.exists(model_path):
            print("@ Load trained model from {}.".format(model_path))
            resume_ckpt = torch.load(model_path, map_location='cpu', weights_only=False)
            state_dict = util.extract_model_state_dict(
                resume_ckpt, is_data_parallel=isinstance(net, nn.DataParallel)
            )
            state_dict = remove_placeholder(state_dict)
            net.load_state_dict(state_dict, strict=False)
        else:
            raise ValueError("Model not found.")

    def restore_training_state(optimizer, scheduler):
        start_ep = 0
        best = 0.0
        if isinstance(resume_ckpt, dict) and 'optimizer' in resume_ckpt:
            optimizer.load_state_dict(resume_ckpt['optimizer'])
            if 'scheduler' in resume_ckpt:
                scheduler.load_state_dict(resume_ckpt['scheduler'])
            start_ep = int(resume_ckpt.get('epoch', 0))
            best = float(resume_ckpt.get('best_acc', 0.0))
            print(f"@ Resumed training state: epoch={start_ep}, best_acc={best:.2f}")
        return start_ep, best

    #-----------------
    # Prepare Data
    #-----------------
    print("Loading the data.")
    trainloader, testloader, classes = load_cifar10()

    #-----------------
    # Test
    #-----------------
    if args.test:
        print("Mode: Test only.")
        test_accu(testloader, net, device)
        if 'pg' in _ARCH:
            sparsity(testloader, net, device)

    #-----------------
    # Finetune
    #-----------------
    elif args.finetune:
        print("num epochs = {}".format(args.num_epoch))
        initial_lr = args.init_lr
        print("init lr = {}".format(initial_lr))
        optimizer = build_optimizer(net, initial_lr, 0.0, args.gate_lr)
        lr_decay_milestones = [100, 150, 200]
        print("milestones = {}".format(lr_decay_milestones))
        scheduler = optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=lr_decay_milestones,
            gamma=0.1,
            last_epoch=args.last_epoch)
        start_epoch, init_best_acc = restore_training_state(optimizer, scheduler)
        print("Start finetuning from epoch {}.".format(start_epoch + 1))
        epoch_history = []
        freeze_info = {}
        best_acc = train_model(trainloader, testloader, net,
                               optimizer, scheduler, start_epoch, device, teacher_net,
                               init_best_acc=init_best_acc, epoch_history=epoch_history,
                               resume_ckpt=resume_ckpt, freeze_info_out=freeze_info)
        final_acc, n_eval = test_accu(testloader, net, device, return_total=True)
        upd_sparsity = sparsity(testloader, net, device) if 'pg' in _ARCH else None
        if args.results_json or args.save:
            out_json = args.results_json or os.path.join(
                os.path.dirname(os.path.abspath(__file__)), 'results', f'results_{_ARCH}-finetune.json'
            )
            payload = metrics_util.build_results_payload(
                _ARCH + '-finetune', final_acc, best_acc, n_eval, args, net,
                update_sparsity=upd_sparsity, repo_dir=os.path.dirname(os.path.abspath(__file__)),
                epoch_history=epoch_history,
                freeze_epoch=freeze_info.get('freeze_epoch'),
                pre_freeze_cycle_active_mean_last5=freeze_info.get('pre_freeze_cycle_active_mean_last5'),
            )
            metrics_util.write_results_json(out_json, payload)

    #-----------------
    # Train
    #-----------------
    else:
        print("num epochs = {}".format(args.num_epoch))
        #-----------
        # Optimizer
        #-----------
        initial_lr = args.init_lr
        optimizer = build_optimizer(net, initial_lr, args.weight_decay, args.gate_lr)

        #-----------
        # Scheduler
        #-----------
        print("Use linear learning rate decay.")
        lambda1 = lambda epoch: (1.0 - epoch / args.num_epoch)  # linear decay
        # lambda1 = lambda epoch : (0.7**epoch) # exponential decay
        scheduler = optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda1,
            last_epoch=args.last_epoch)

        start_epoch, init_best_acc = restore_training_state(optimizer, scheduler)
        print("Start training from epoch {}.".format(start_epoch + 1))
        epoch_history = []
        freeze_info = {}
        best_acc = train_model(trainloader, testloader, net,
                               optimizer, scheduler, start_epoch, device, teacher_net,
                               init_best_acc=init_best_acc, epoch_history=epoch_history,
                               resume_ckpt=resume_ckpt, freeze_info_out=freeze_info)
        final_acc, n_eval = test_accu(testloader, net, device, return_total=True)
        upd_sparsity = sparsity(testloader, net, device) if 'pg' in _ARCH else None

        # Analyze adaptive PG metrics
        analyze_adaptive_pg_metrics(net, testloader, device)

        if args.results_json or args.save:
            out_json = args.results_json or os.path.join(
                os.path.dirname(os.path.abspath(__file__)), 'results', f'results_{_ARCH}.json'
            )
            payload = metrics_util.build_results_payload(
                _ARCH, final_acc, best_acc, n_eval, args, net,
                update_sparsity=upd_sparsity, repo_dir=os.path.dirname(os.path.abspath(__file__)),
                epoch_history=epoch_history,
                freeze_epoch=freeze_info.get('freeze_epoch'),
                pre_freeze_cycle_active_mean_last5=freeze_info.get('pre_freeze_cycle_active_mean_last5'),
            )
            metrics_util.write_results_json(out_json, payload)


if __name__ == "__main__":
    main()
