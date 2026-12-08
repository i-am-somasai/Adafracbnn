#!/usr/bin/env python3
"""Fallback budget finalization: top-k per layer to target budget, then 30-epoch frozen-gate fine-tune."""
import argparse
import copy
import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import model.fracbnn_cifar10 as m  # noqa: E402
import utils.metrics as metrics_util  # noqa: E402
import utils.quantization as q  # noqa: E402
import utils.utils as util  # noqa: E402
import torchvision  # noqa: E402
import torchvision.transforms as transforms  # noqa: E402


def apply_topk_hard_gates(net, target_sparsity=0.15):
    """Select top-k channels per adaptive PG layer, hard-set logits to +/-10, and freeze."""
    layers = metrics_util.get_adaptive_pg_layers(net)
    if not layers:
        raise ValueError("No adaptive_pg PGBinaryConv2d layers found in model.")

    per_layer_k = {}
    with torch.no_grad():
        for name, module in layers:
            n_ch = module.gate_logits.numel()
            k = max(0, min(n_ch, int(round(target_sparsity * n_ch))))
            scores = module.gate_logits.detach().clone()
            new_logits = torch.full_like(scores, -10.0)
            if k > 0:
                topk_idx = torch.topk(scores, k=k, largest=True).indices
                new_logits[topk_idx] = 10.0
            module.gate_logits.copy_(new_logits)
            module.gate_logits.requires_grad_(False)
            module.set_temperature(1.0)
            per_layer_k[name] = k
    return per_layer_k


def load_cifar10_raw(data_dir, batch_size, seed=None):
    """Load CIFAR-10 with raw [0,1] inputs matching adaptive-pg student training."""
    transform_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, 4),
        transforms.ToTensor(),
    ])
    transform_test = transforms.Compose([transforms.ToTensor()])

    loader_kwargs = {}
    if seed is not None:
        g = torch.Generator()
        g.manual_seed(seed)
        loader_kwargs["generator"] = g
        loader_kwargs["worker_init_fn"] = util.seed_worker

    trainset = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=transform_train
    )
    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=batch_size, shuffle=True, num_workers=2,
        pin_memory=True, drop_last=True, **loader_kwargs
    )
    testset = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=transform_test
    )
    testloader = torch.utils.data.DataLoader(
        testset, batch_size=batch_size, shuffle=False, num_workers=2,
        pin_memory=True, drop_last=True
    )
    return trainloader, testloader


def evaluate(net, testloader, device, max_batches=None):
    """Evaluate accuracy and PG update sparsity on testloader."""
    net.eval()
    correct = 0
    total = 0
    total_out = 0.0
    total_high = 0.0
    with torch.no_grad():
        for i, data in enumerate(testloader):
            if max_batches is not None and i >= max_batches:
                break
            images, labels = data[0].to(device), data[1].to(device)
            outputs = net(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            for mod in net.modules():
                if isinstance(mod, q.PGBinaryConv2d):
                    total_out += float(mod.num_out.sum().item())
                    total_high += float(mod.num_high.sum().item())
    acc = 100.0 * correct / total if total > 0 else 0.0
    upd_sparsity = 100.0 - (total_high / total_out) * 100.0 if total_out > 0 else 0.0
    return acc, total, upd_sparsity


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Finalize Ada-FracBNN budget via per-layer top-k + frozen-gate fine-tune"
    )
    parser.add_argument("--checkpoint", "-c", type=str, required=True,
                        help="Path to adaptive-pg or adaptive-pg-kd checkpoint (.pt)")
    parser.add_argument("--teacher_path", "-tp", type=str, default=None,
                        help="Optional pretrained teacher path; enables KD during fine-tuning")
    parser.add_argument("--target_sparsity", "-ts", type=float, default=0.15)
    parser.add_argument("--epochs", "-e", type=int, default=30)
    parser.add_argument("--batch_size", "-b", type=int, default=128)
    parser.add_argument("--init_lr", "-lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", "-wd", type=float, default=1e-5)
    parser.add_argument("--kd_temperature", "-temp", type=float, default=4.0)
    parser.add_argument("--kd_alpha", "-alpha", type=float, default=0.7)
    parser.add_argument("--data_dir", "-d", type=str, default="/tmp/cifar10_data")
    parser.add_argument("--out_dir", "-o", type=str, default="results")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max_batches", type=int, default=None)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    util.set_seed(args.seed)

    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    num_gpus = max(1, torch.cuda.device_count())
    net = m.resnet20(
        batch_size=args.batch_size, num_gpus=num_gpus,
        adaptive_pg=True, target_sparsity=args.target_sparsity
    )
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state_dict = util.extract_model_state_dict(ckpt, is_data_parallel=False)
    state_dict = {k: v for k, v in state_dict.items() if "encoder.placeholder" not in k}
    net.load_state_dict(state_dict, strict=False)

    per_layer_k = apply_topk_hard_gates(net, target_sparsity=args.target_sparsity)
    print(f"Applied per-layer top-k hard gates (total kept={sum(per_layer_k.values())}/672)")

    teacher_net = None
    use_kd = args.teacher_path is not None
    if use_kd:
        if not os.path.exists(args.teacher_path):
            raise FileNotFoundError(f"Teacher checkpoint not found: {args.teacher_path}")
        teacher_net = m.fp_resnet20(num_classes=10)
        t_ckpt = torch.load(args.teacher_path, map_location="cpu", weights_only=False)
        t_state = util.extract_model_state_dict(t_ckpt, is_data_parallel=False)
        teacher_net.load_state_dict(t_state, strict=True)
        if torch.cuda.device_count() > 1:
            teacher_net = nn.DataParallel(teacher_net)
        teacher_net.to(device).eval()
        kd_criterion = q.KnowledgeDistillationLoss(
            temperature=args.kd_temperature, alpha=args.kd_alpha
        ).to(device)
        norm_mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
        norm_std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)

    if torch.cuda.device_count() > 1:
        net = nn.DataParallel(net)
    net.to(device)

    trainloader, testloader = load_cifar10_raw(args.data_dir, args.batch_size, seed=args.seed)
    trainable = [p for p in net.parameters() if p.requires_grad]
    optimizer = optim.Adam(trainable, lr=args.init_lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda ep: 1.0 - ep / max(args.epochs, 1)
    )
    ce_criterion = nn.CrossEntropyLoss().to(device)

    best_acc = 0.0
    final_acc = 0.0
    n_eval = 0
    upd_sparsity = 0.0

    for epoch in range(args.epochs):
        net.train()
        total_loss = 0.0
        n_batches = 0
        for i, data in enumerate(trainloader):
            if args.max_batches is not None and i >= args.max_batches:
                break
            inputs, labels = data[0].to(device), data[1].to(device)
            optimizer.zero_grad()
            outputs = net(inputs)
            if use_kd:
                with torch.no_grad():
                    t_inputs = (inputs - norm_mean) / norm_std
                    t_outputs = teacher_net(t_inputs)
                loss = kd_criterion(outputs, t_outputs, labels)
            else:
                loss = ce_criterion(outputs, labels)
            for name, param in net.named_parameters():
                if "threshold" in name:
                    loss = loss + 0.00001 * 0.5 * torch.norm(param) ** 2
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        avg_loss = total_loss / max(n_batches, 1)
        final_acc, n_eval, upd_sparsity = evaluate(net, testloader, device, max_batches=args.max_batches)
        best_acc = max(best_acc, final_acc)
        print(
            f"Finalize Epoch [{epoch + 1}/{args.epochs}] "
            f"Train Loss: {avg_loss:.6f} | Test Acc: {final_acc:.1f}% | Update Sparsity: {upd_sparsity:.1f}%"
        )

    arch = "adaptive-pg-kd-finalized" if use_kd else "adaptive-pg-finalized"
    os.makedirs(args.out_dir, exist_ok=True)
    model_out = os.path.join(args.out_dir, f"model_{arch}.pt")
    base_state = copy.deepcopy((net.module if isinstance(net, nn.DataParallel) else net).state_dict())
    torch.save(base_state, model_out)

    payload = metrics_util.build_results_payload(
        arch=arch,
        final_acc=final_acc,
        best_acc=best_acc,
        n_eval_images=n_eval,
        args_obj=args,
        net=net,
        update_sparsity=upd_sparsity,
        repo_dir=REPO_ROOT,
    )
    results_path = os.path.join(args.out_dir, f"results_{arch}.json")
    metrics_util.write_results_json(results_path, payload)

    _, msg = metrics_util.evaluate_gate_check(payload, args.target_sparsity)
    print(msg)


if __name__ == "__main__":
    main()
