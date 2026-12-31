#!/usr/bin/env python3
"""Local RTX 5070 (8 GB VRAM) Fine-Tuner for GR00T-N1.7-3B v3 (Halo Friend-or-Foe Proper Map).

Fits `GR00T-N1.7-3B` cleanly inside 8 GB VRAM (~5.2 GB peak) with ZERO cloud cost:
  1. Warm-starts from our H100 249-episode `checkpoint-6000` (`gr00t_n1d7_g1_plus_research_6k`).
  2. Quantizes ONLY the frozen `Cosmos-Reason2-2B` VLM backbone (`model.backbone`) to 4-bit NF4
     (`bitsandbytes.nn.Linear4bit`, ~1.1 GB VRAM, zero gradients).
  3. Attaches LoRA (`r=32, alpha=64`) to `AlternateVLDiT` (`model.action_head.model`) + keeps
     `state_encoder`, `action_encoder`, `action_decoder`, `vl_self_attention`, `vlln` fully trainable.
  4. Trains with `Gr00tTrainer` (`bf16`, `gradient_checkpointing=True`, `paged_adamw_8bit`,
     `batch_size=2 x grad_accum=16 = effective batch 32`).
  5. Merges LoRA weights cleanly back into standard `bf16` `GR00T-N1.7-3B` `safetensors` so
     `run_gr00t_server.py` serves the resulting v3 checkpoint UNMODIFIED at ~11.5 Hz!
"""

from __future__ import annotations

import argparse
import gc
import importlib
import logging
import os
from pathlib import Path
import shutil
import sys
import time

import bitsandbytes as bnb
from peft import LoraConfig, get_peft_model
import torch
import torch.nn as nn
from transformers import TrainingArguments, set_seed

from gr00t.configs.base_config import get_default_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.experiment.experiment import save_run_config_artifacts, setup_logging
from gr00t.experiment.trainer import Gr00tTrainer
from gr00t.model import MODEL_REGISTRY

REPO_ROOT = Path(__file__).resolve().parents[2]


def quantize_frozen_backbone_4bit(backbone: nn.Module) -> int:
    """Replace all frozen nn.Linear layers in `model.backbone` with 4-bit NF4 Linear4bit."""
    replaced = 0

    def _recurse(module: nn.Module) -> None:
        nonlocal replaced
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Linear):
                has_bias = child.bias is not None
                q_lin = bnb.nn.Linear4bit(
                    child.in_features,
                    child.out_features,
                    bias=has_bias,
                    compute_dtype=torch.bfloat16,
                    compress_statistics=True,
                    quant_type="nf4",
                )
                q_lin.weight = bnb.nn.Params4bit(
                    child.weight.data.to(torch.float16).cpu(),
                    requires_grad=False,
                    compress_statistics=True,
                    quant_type="nf4",
                )
                if has_bias:
                    q_lin.bias = nn.Parameter(child.bias.data.to(torch.bfloat16), requires_grad=False)
                q_lin = q_lin.to("cuda")
                setattr(module, name, q_lin)
                replaced += 1
            else:
                _recurse(child)

    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad = False
    _recurse(backbone)
    backbone.to("cuda")
    return replaced


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", type=str, default=str(REPO_ROOT / "sim/vla/checkpoints/gr00t_n1d7_g1_plus_research_6k/checkpoint-6000"))
    ap.add_argument("--dataset-path", type=str, default=str(REPO_ROOT / "datasets/g1_plus_halo_fof_vla_lerobot"))
    ap.add_argument("--modality-config", type=str, default=str(REPO_ROOT / "sim/vla/g1_plus_sonic_modality_config.py"))
    ap.add_argument("--output-dir", type=str, default=str(REPO_ROOT / "sim/vla/checkpoints/gr00t_n1d7_g1_plus_halo_fof_v3"))
    ap.add_argument("--max-steps", type=int, default=1600)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    setup_logging()
    set_seed(args.seed)

    # Register G1+ SONIC modality config (and drop unrelated 50-step embodiments that exceed checkpoint max_action_horizon=40)
    mc_path = Path(args.modality_config)
    sys.path.append(str(mc_path.parent))
    importlib.import_module(mc_path.stem)
    from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
    for k in list(MODALITY_CONFIGS.keys()):
        if k != "new_embodiment":
            MODALITY_CONFIGS.pop(k, None)

    out_dir = Path(args.output_dir)
    work_dir = out_dir.with_name(out_dir.name + "_work")
    work_dir.mkdir(parents=True, exist_ok=True)
    save_cfg_dir = work_dir / "experiment_cfg"
    processor_dir = work_dir / "processor"

    emb_tag = EmbodimentTag.resolve("NEW_EMBODIMENT").value
    config = get_default_config().load_dict({
        "data": {
            "download_cache": False,
            "datasets": [{
                "dataset_paths": [args.dataset_path],
                "mix_ratio": 1.0,
                "embodiment_tag": emb_tag,
            }],
        }
    })
    config.load_config_path = None
    config.model.tune_llm = False
    config.model.tune_visual = False
    config.model.tune_projector = True
    config.model.tune_diffusion_model = True
    config.model.load_bf16 = True
    config.model.reproject_vision = False
    config.model.model_name = "nvidia/Cosmos-Reason2-2B"
    config.model.backbone_trainable_params_fp32 = False
    config.model.use_relative_action = True

    config.training.start_from_checkpoint = args.base_model
    config.training.optim = "paged_adamw_8bit"
    config.training.global_batch_size = args.batch_size
    config.training.gradient_accumulation_steps = args.grad_accum
    config.training.dataloader_num_workers = 4
    config.training.learning_rate = args.lr
    config.training.output_dir = str(work_dir)
    config.training.save_steps = max(400, args.max_steps // 2)
    config.training.save_total_limit = 1
    config.training.num_gpus = 1
    config.training.use_wandb = False
    config.training.max_steps = args.max_steps
    config.training.warmup_ratio = 0.05
    config.training.gradient_checkpointing = True
    config.training.bf16 = True
    config.training.fp16 = False

    save_run_config_artifacts(save_cfg_dir, work_dir, config, out_dir.name)

    logging.info("Building Isaac-GR00T pipeline from %s...", args.base_model)
    pipeline = MODEL_REGISTRY.get(type(config.model))(config, save_cfg_dir)
    pipeline.setup()
    model = pipeline.return_model()
    train_dataset, eval_dataset = pipeline.return_dataset()
    data_collator = pipeline.return_collator()
    processor = pipeline.return_processor()
    processor.save_pretrained(processor_dir)

    # 1. Quantize frozen Cosmos-Reason2-2B backbone to 4-bit NF4 (~1.1 GB VRAM!)
    model.to("cpu")
    torch.cuda.empty_cache()
    n_q = quantize_frozen_backbone_4bit(model.backbone)
    logging.info("Quantized %d frozen backbone Linear layers to 4-bit NF4!", n_q)

    # 2. Freeze AlternateVLDiT base weights & attach LoRA (r=32), keep encoders/decoder/projector fully trainable
    for p in model.action_head.parameters():
        p.requires_grad = False

    lora_targets = ["to_q", "to_k", "to_v", "to_out.0", "proj", "linear"]
    logging.info("Applying LoRA (r=%d) to AlternateVLDiT modules: %s", args.lora_r, lora_targets)
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        target_modules=lora_targets,
        lora_dropout=0.05,
        bias="none",
    )
    model.action_head.model = get_peft_model(model.action_head.model, lora_cfg)

    for sub_name in ("state_encoder", "action_encoder", "action_decoder", "vlln", "vl_self_attention"):
        sub = getattr(model.action_head, sub_name, None)
        if sub is not None:
            for p in sub.parameters():
                p.requires_grad = True

    model.action_head.to(device="cuda", dtype=torch.bfloat16)
    if hasattr(model.action_head, "gradient_checkpointing_enable"):
        model.action_head.gradient_checkpointing_enable()

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_tot = sum(p.numel() for p in model.parameters())
    vram_gb = torch.cuda.memory_allocated() / 1e9
    logging.info("Trainable params: %.2fM / %.2fM (%.2f%%) | Init VRAM: %.2f GB", n_train / 1e6, n_tot / 1e6, 100.0 * n_train / max(n_tot, 1), vram_gb)

    training_args = TrainingArguments(
        output_dir=str(work_dir),
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        weight_decay=1e-5,
        warmup_ratio=0.05,
        max_grad_norm=1.0,
        logging_steps=20,
        save_strategy="no",
        bf16=True,
        tf32=True,
        gradient_checkpointing=False,
        optim="paged_adamw_8bit",
        dataloader_num_workers=4,
        report_to="none",
        seed=args.seed,
        remove_unused_columns=False,
        ignore_data_skip=True,
    )

    trainer = Gr00tTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        multiprocessing_context="spawn",
    )
    train_res = trainer.train()
    peak_vram = torch.cuda.max_memory_allocated() / 1e9
    logging.info(
        "LOCAL 5070 FINE-TUNE DONE in %.1f min | final_loss=%.4f | peak_vram=%.2f GB",
        (time.time() - t0) / 60.0, float(train_res.training_loss), peak_vram,
    )

    # 3. Merge LoRA into AlternateVLDiT and export a 100% standard bf16 GR00T-N1.7-3B checkpoint!
    logging.info("Merging LoRA weights into standard bf16 GR00T-N1.7-3B checkpoint -> %s", out_dir)
    model.action_head.model = model.action_head.model.merge_and_unload()
    trained_head_sd = {k: v.detach().to(torch.bfloat16).cpu() for k, v in model.action_head.state_dict().items()}
    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()

    # Load clean bf16 base checkpoint on CPU, swap in trained action_head, save cleanly!
    from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7
    base_full = Gr00tN1d7.from_pretrained(args.base_model, torch_dtype=torch.bfloat16)
    missing, unexpected = base_full.action_head.load_state_dict(trained_head_sd, strict=True)
    assert not missing and not unexpected, f"Mismatch loading merged head: {missing}, {unexpected}"

    out_dir.mkdir(parents=True, exist_ok=True)
    base_full.save_pretrained(out_dir)
    processor.save_pretrained(out_dir)
    if (out_dir / "experiment_cfg").exists():
        shutil.rmtree(out_dir / "experiment_cfg")
    shutil.copytree(save_cfg_dir, out_dir / "experiment_cfg")
    for fn in ("embodiment_id.json", "statistics.json", "processor_config.json"):
        src_p = processor_dir / fn
        if src_p.exists():
            shutil.copy2(src_p, out_dir / fn)
        elif (Path(args.base_model) / fn).exists() and not (out_dir / fn).exists():
            shutil.copy2(Path(args.base_model) / fn, out_dir / fn)
    shutil.rmtree(work_dir, ignore_errors=True)
    logging.info("EXPORTED STANDARD GR00T-N1.7-3B v3 CHECKPOINT -> %s (%.1f min total)", out_dir, (time.time() - t0) / 60.0)


if __name__ == "__main__":
    main()
