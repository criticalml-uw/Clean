"""
Unified LLaMA Pretraining Script

Optimizers: clean, qclean

Usage examples:
  # Single GPU
  python pretrain.py --single_gpu --model_config configs/llama_60m.json \
      --batch_size 8 --total_batch_size 512 --optimizer clean --lr 4.4e-3 \
      --rank 64 --subspace_update_interval 0

  # Multi-GPU with torchrun
  torchrun --nproc_per_node=4 pretrain.py --model_config configs/llama_350m.json \
      --batch_size 16 --total_batch_size 512 --optimizer clean --lr 4.4e-3 \
      --rank 256 --subspace_update_interval 0

  # Quantized optimizer state
  torchrun --nproc_per_node=4 pretrain.py --model_config configs/llama_350m.json \
      --batch_size 16 --total_batch_size 512 --optimizer qclean --lr 4.4e-3 \
      --rank 256 --subspace_update_interval 0 --quantize_q --quantize_m --quantize_v
"""

import argparse
import functools
import glob
import json
import os
import random
import shutil
import time
import gc

import datasets
import datasets.distributed
import huggingface_hub.hf_file_system as hf_file_system
import numpy as np
import torch
import torch.distributed as dist
import torch.utils.data
import transformers
import wandb
from loguru import logger
from tqdm import tqdm
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM
from transformers import GenerationConfig

from optimizer.clean import Clean
from optimizer.qclean import QClean
from peft_pretraining import training_utils, args_utils
from peft_pretraining.dataloader import PreprocessedIterableDataset
from peft_pretraining.env_utils import load_env_file
from peft_pretraining.modeling_llama import LlamaForCausalLM

transformers.logging.set_verbosity_error()

load_env_file()

for _backoff_name in ("http_backoff", "http_stream_backoff"):
    _backoff_fn = getattr(hf_file_system, _backoff_name, None)
    if _backoff_fn is not None:
        setattr(hf_file_system, _backoff_name, functools.partial(
            _backoff_fn, max_retries=12, base_wait_time=10, max_wait_time=600,
        ))

OPTIMIZER_CHOICES = ["clean", "qclean"]


# =============================================================================
# Argument Parsing
# =============================================================================

def parse_args(args):
    parser = argparse.ArgumentParser(description="Unified LLaMA pretraining script",
                                     allow_abbrev=False)

    # Model
    parser.add_argument("--model_config", type=str, required=True)
    parser.add_argument("--use_hf_model", default=False, action="store_true")
    parser.add_argument("--continue_from", type=str, default=None)

    # Data / batching
    parser.add_argument("--batch_size", type=int, required=True)
    parser.add_argument("--gradient_accumulation", type=int, default=None)
    parser.add_argument("--total_batch_size", type=int, default=None,
                        help="Fix effective batch size across model sizes (e.g. 512)")
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--data_dir", type=str, default=os.environ.get("C4_DIR") or None,
                        help="Directory holding a local copy of the C4 shards "
                             "(c4-train.*.json.gz / c4-validation.*.json.gz). Defaults to "
                             "$C4_DIR. When neither is set, C4 is streamed from HuggingFace "
                             "over HTTPS exactly as before -- which is the only option on a "
                             "machine with no local copy, and impossible on a cluster whose "
                             "compute nodes have no internet.")

    # Training
    parser.add_argument("--optimizer", type=str, default="clean", choices=OPTIMIZER_CHOICES)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--scheduler", type=str, default="cosine",
                        choices=["linear", "cosine", "cosine_restarts"])
    parser.add_argument("--min_lr_ratio", type=float, default=0.1)
    parser.add_argument("--activation_checkpointing", action="store_true")
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--warmup_steps", type=int, default=1_000)
    parser.add_argument("--num_training_steps", type=int, default=10_000)
    parser.add_argument("--max_train_tokens", type=training_utils.max_train_tokens_to_number, default=None,
                        help="Number of tokens to train on. Overwrites num_training_steps. "
                             "Supports M and B suffixes (e.g. 100M or 1B).")
    parser.add_argument("--grad_clipping", type=float, default=1.0)
    parser.add_argument("--dtype", type=str, default="float32")
    parser.add_argument("--seed", type=int, default=0)

    # Logging / saving
    parser.add_argument("--eval_every", type=int, default=5_000)
    parser.add_argument("--save_every", type=int, default=10_000)
    parser.add_argument(
        "--keep_checkpoints", type=int, default=2,
        help="How many of the most recent model_N/ checkpoints to keep on disk; older "
             "ones are deleted after each successful save. Checkpoints are ~3 GB here "
             "against a 100 GB quota, so an unrotated run at a tight --save_every runs "
             "out of disk partway through. 2, not 1, so a torn newest checkpoint (killed "
             "mid-write) still leaves a resumable one behind. 0 disables pruning.")
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument("--tags", type=str, default=None)
    parser.add_argument("--name", type=str, default="test")
    parser.add_argument("--analysis_name", type=str, default="pretraining")

    # Common optimizer betas
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)

    # ---- Preconditioner parameters ----
    parser.add_argument("--precondition_frequency", type=int, default=10,
                        help="How often to update the preconditioner")
    parser.add_argument("--max_precond_dim", type=int, default=10000,
                        help="Maximum dimension for preconditioning; larger matrices get plain Adam")
    parser.add_argument("--merge_dims", action="store_true",
                        help="Merge dimensions of the preconditioner")
    parser.add_argument("--normalize_grads", action="store_true",
                        help="Normalize the update per layer")
    parser.add_argument("--shampoo_beta", type=float, default=-1,
                        help="If >= 0, use this beta for the preconditioner moving average "
                             "instead of --beta2")
    parser.add_argument("--correct_bias", action="store_true", default=True,
                        help="Whether to use bias correction")

    # ---- Nystrom parameters ----
    parser.add_argument("--rank", type=int, default=128,
                        help="Nystrom rank r of the left and right preconditioner factors")
    parser.add_argument("--rank_l", type=int, default=None,
                        help="clean: Nystrom rank of the left factor U_L (the m / "
                             "output side of an (m, n) weight). Default: --rank.")
    parser.add_argument("--rank_r", type=int, default=None,
                        help="clean: Nystrom rank of the right factor U_R (the n / "
                             "input side of an (m, n) weight). Default: --rank.")
    parser.add_argument("--subspace_update_interval", type=int, default=100,
                        help="How many steps share one Nystrom probe seed. Seeding replaces the "
                             "warm start. 0 disables seeding.")
    parser.add_argument("--nystrom_limiter_gamma", type=float, default=1.05,
                        help="Fira's norm-growth limiter (Eq. 12), active only "
                             "with --compensation off. Caps ||res_t|| at "
                             "gamma*||res_{t-1}||. NOT Fira's 1.01: here the natural "
                             "step-over-step ratio has median 0.994, so 1.01 binds on 42.8%% of "
                             "steps and ratchets the residual down to 0.63-0.71x. 0 disables.")
    parser.add_argument("--nystrom_oversample", type=int, default=8,
                        help="Extra Nystrom probe columns p. Each refresh "
                             "sketches with rank+p columns and truncates back to rank. "
                             "Measured relative error of the preconditioner recursion: 0.54 at "
                             "p=0 versus 0.15 at p=8. Costs O((m+n)p) transients, no extra "
                             "stored state. 0 reproduces the un-oversampled behaviour.")
    parser.add_argument("--nystrom_power_iters", type=int, default=1,
                        help="q -- subspace-iteration passes inside each Nystrom "
                             "sketch. Each costs one extra application of L/R per refresh "
                             "and sharpens the captured subspace. 0 reproduces the plain "
                             "single-pass sketch.")
    parser.add_argument("--nystrom_no_warm_start", action="store_true",
                        help="Draw a fresh Gaussian probe each refresh instead of "
                             "seeding the sketch with the previous subspace. Warm starting "
                             "holds the (U_L, U_R) frame still between refreshes, which "
                             "matters because exp_avg_sq is not transported.")

    # ---- Compensation ----
    parser.add_argument("--compensation", type=str, default="thin",
                        choices=["off", "thin", "ambient", "auto"],
                        help="What optimizer state the out-of-subspace blocks A/B/C get. "
                             "'off' = the raw gradient times one global scalar. "
                             "'thin' = momentum for the two thin "
                             "blocks, stored as (m,r2)+(r1,n), plus a pooled second moment for "
                             "all three; block C keeps the raw gradient, since smoothing it is "
                             "the only part that would cost O(mn). 'ambient' = one (m,n) "
                             "momentum feeding all three blocks, matching ALSO. 'auto' = per "
                             "layer, whichever of thin/ambient is smaller.")
    parser.add_argument("--comp_gamma", type=float, default=1.01,
                        help="Per-block norm-growth limiter: each of A/B/C may grow by at most "
                             "this factor per step and may shrink freely, measured against its "
                             "own previous POST-limit norm so the cap compounds as gamma^k. One "
                             "per block rather than one over the sum, since A and B move with "
                             "the subspace while C is the untracked bulk. 0 disables.")
    parser.add_argument("--comp_p_like_main", action="store_true",
                        help="clean: on a subspace refresh, leave the pooled second "
                             "moments p_A/p_B/p_C in place, as the main block's exp_avg_sq "
                             "is, instead of transporting them onto the new frame.")
    parser.add_argument("--comp_main_like_p", action="store_true",
                        help="clean: on a subspace refresh, transport the main block's "
                             "exp_avg_sq onto the new frame through the elementwise-squared "
                             "rotations, exactly as p_A/p_B are, instead of leaving it in place.")
    parser.add_argument("--comp_full_p", action="store_true",
                        help="clean: give blocks A and B a full elementwise second moment "
                             "((m,r2) and (r1,n)) instead of the pooled per-column p_A / "
                             "per-row p_B, and leave it in place on a subspace refresh, as "
                             "the main block's exp_avg_sq is.")
    parser.add_argument("--comp_reproject", action="store_true",
                        help="clean, with --comp_full_p: project block "
                             "A's normalized update back onto the complement of U_L and block "
                             "B's onto the complement of U_R, before the --comp_gamma limiter, "
                             "so the per-neuron scaling does not leak into the main block.")
    parser.add_argument("--comp_exact_transport", action="store_true",
                        help="clean, --compensation thin: on a subspace refresh, project the "
                             "momentum held by Main, A and B together onto the new Main/A/B "
                             "blocks, keeping the cross-block terms that Eq. 14 drops. Only the "
                             "part that lands in block C is lost.")

    # ---- Quantization parameters (qclean) ----
    parser.add_argument("--quantize_q", action="store_true",
                        help="Quantize the Nystrom eigenvector matrices U_L and U_R")
    parser.add_argument("--quantize_gg", action="store_true",
                        help="qclean: quantize the Nystrom eigenvalues Lam_L and Lam_R")
    parser.add_argument("--gg_bits", type=int, default=8,
                        help="Quantization bits for Lam_L and Lam_R (4 or 8)")
    parser.add_argument("--quantize_m", action="store_true",
                        help="Quantize the first moments: exp_avg and the compensation momenta "
                             "M_A/M_B (thin) or M_amb (ambient). They are dequantized, updated, "
                             "and requantized every step.")
    parser.add_argument("--quantize_v", action="store_true",
                        help="Quantize the second moment exp_avg_sq (bitsandbytes blockwise "
                             "dynamic 8-bit). It is dequantized, updated, and requantized "
                             "every step.")
    parser.add_argument("--v_group_size", type=int, default=256,
                        help="Block size for quantization of the second moment")
    parser.add_argument("--wandb_entity", type=str, default=os.environ.get("WANDB_ENTITY"),
                        help="W&B team/entity to log to. Defaults to WANDB_ENTITY from "
                             ".env; if that is unset, W&B uses your default entity")
    parser.add_argument("--wandb_project", type=str,
                        default=os.environ.get("WANDB_PROJECT", "quantized-soap"),
                        help="W&B project name — all runs log here for easy comparison. "
                             "Defaults to WANDB_PROJECT from .env")

    # Distributed / single GPU
    parser.add_argument("--single_gpu", default=False, action="store_true")

    args = parser.parse_args(args)

    if args.rank_l is None:
        args.rank_l = args.rank
    if args.rank_r is None:
        args.rank_r = args.rank

    args = args_utils.check_args_torchrun_main(args)
    return args


# =============================================================================
# Evaluation
# =============================================================================

def load_c4(split, data_dir=None):
    """Return the C4 `split` as a streaming dataset, locally if we have a copy.

    `data_dir` (--data_dir / $C4_DIR) points at a directory of the raw shards, e.g.
    /network/datasets/c4/c4/en on Mila or $SLURM_TMPDIR/c4 after staging on a cluster
    whose compute nodes have no outbound internet. Reading them produces the same
    document stream as the Hub does -- hashing the first 200 documents of
    shuffle(seed=42) gives 1604a402dcc7d8424e3ece2a either way -- while removing the
    HTTP layer, whose retry path cannot recover from a dropped connection (it retries
    the read against an httpx client that has already been closed, which is what ended
    job 10783970 at step 65 of 1750).

    With `data_dir` unset this is exactly the previous behaviour, so a checkout with no
    local copy, on any cluster, keeps working untouched.

    NOTE the local files report a different `num_shards` than the Hub (102 vs 1024,
    since the json builder groups files). The single-process stream is identical, but
    that number is what HuggingFace divides among the DataLoader workers, so batch
    composition differs between the two sources at --workers > 1. `data_dir` is logged
    to the W&B config so a run records which one it used.
    """
    if not data_dir:
        logger.info(f"C4 {split}: streaming from HuggingFace (no --data_dir/$C4_DIR set)")
        return datasets.load_dataset("allenai/c4", "en", split=split, streaming=True)

    pattern = os.path.join(data_dir, f"c4-{split}.*.json.gz")
    files = sorted(glob.glob(pattern))
    if not files:
        # Loud, not a silent fall back to streaming: on a cluster with no outbound
        # internet the fallback cannot work, and where it can it would quietly change
        # the data path of a run that asked for local files.
        raise FileNotFoundError(
            f"--data_dir/$C4_DIR is {data_dir!r} but no files match {pattern!r}. "
            f"Point it at a directory of raw C4 shards, or unset it to stream from "
            f"HuggingFace."
        )
    logger.info(f"C4 {split}: {len(files)} local shards from {data_dir}")
    # The json builder calls its only split "train" whatever the files hold.
    return datasets.load_dataset("json", data_files=files, split="train", streaming=True)



@torch.no_grad()
def evaluate_model(model, preprocess_batched, pad_idx, global_rank, world_size, device, batch_size, single_gpu, data_dir=None):
    _time = time.time()
    val_data = load_c4("validation", data_dir)
    val_data = val_data.shuffle(seed=42)
    logger.info(f"Loaded validation dataset in {time.time() - _time:.2f} seconds")

    if not single_gpu:
        val_data = datasets.distributed.split_dataset_by_node(val_data, rank=global_rank, world_size=world_size)

    val_data_mapped = val_data.map(
        preprocess_batched,
        batched=True,
        remove_columns=["text", "timestamp", "url"],
    )
    val_data_mapped.batch = lambda batch_size: training_utils.batch_fn(val_data_mapped, batch_size)

    target_eval_tokens = 10_000_000
    evaluated_on_tokens = 0
    total_loss = torch.tensor(0.0).to(device)
    total_batches = 1
    logger.info(f"Eval set prepared in {time.time() - _time:.2f} seconds")

    for batch in val_data_mapped.batch(batch_size=batch_size):
        if evaluated_on_tokens > target_eval_tokens:
            break
        total_batches += 1

        batch = {k: v.to(device) for k, v in batch.items()}
        labels = batch["input_ids"].clone()
        labels[labels == pad_idx] = -100
        loss = model(**batch, labels=labels).loss
        total_loss += loss.detach()

        evaluated_on_tokens += (batch["input_ids"] != pad_idx).sum().item() * world_size

    total_loss = total_loss / total_batches

    if not single_gpu:
        gathered_losses = [torch.zeros_like(total_loss) for _ in range(world_size)]
        dist.all_gather(gathered_losses, total_loss)
        total_loss = sum([t.item() for t in gathered_losses]) / world_size
    else:
        total_loss = total_loss.item()

    return total_loss, evaluated_on_tokens


def build_optimizers(model, args):
    """
    Build the optimizer named by --optimizer.

    Returns:
        list of optimizers
    """
    opt_name = args.optimizer.lower()

    trainable_params = [p for p in model.parameters() if p.requires_grad]

    if opt_name == "clean":
        optimizer = Clean(
            trainable_params, lr=args.lr,
            betas=(args.beta1, args.beta2),
            shampoo_beta=args.shampoo_beta, eps=1e-4,
            limiter_gamma=args.nystrom_limiter_gamma,
            weight_decay=args.weight_decay,
            precondition_frequency=args.precondition_frequency,
            warm_start=not args.nystrom_no_warm_start,
            rank=args.rank,
            rank_l=args.rank_l,
            rank_r=args.rank_r,
            oversample=args.nystrom_oversample,
            power_iters=args.nystrom_power_iters,
            seed_interval=args.subspace_update_interval,
            max_precond_dim=args.max_precond_dim,
            merge_dims=args.merge_dims,
            normalize_grads=args.normalize_grads,
            correct_bias=args.correct_bias,
            compensation=args.compensation,
            comp_gamma=args.comp_gamma,
            p_like_main=args.comp_p_like_main,
            main_like_p=args.comp_main_like_p,
            full_p=args.comp_full_p,
            exact_transport=args.comp_exact_transport,
            reproject=args.comp_reproject,
        )
        logger.info(
            f"Clean: rank_l={args.rank_l}, rank_r={args.rank_r} "
            f"(+{args.nystrom_oversample} oversample), "
            f"T={args.precondition_frequency}, "
            f"seed_interval={args.subspace_update_interval}, "
            f"compensation={args.compensation}, comp_gamma={args.comp_gamma}"
        )
        return [optimizer]

    elif opt_name == "qclean":
        optimizer = QClean(
            trainable_params, lr=args.lr,
            betas=(args.beta1, args.beta2),
            shampoo_beta=args.shampoo_beta, eps=1e-4,
            limiter_gamma=args.nystrom_limiter_gamma,
            weight_decay=args.weight_decay,
            precondition_frequency=args.precondition_frequency,
            rank=args.rank,
            oversample=args.nystrom_oversample,
            power_iters=args.nystrom_power_iters,
            warm_start=not args.nystrom_no_warm_start,
            seed_interval=args.subspace_update_interval,
            max_precond_dim=args.max_precond_dim,
            merge_dims=args.merge_dims,
            normalize_grads=args.normalize_grads,
            correct_bias=args.correct_bias,
            compensation=args.compensation,
            comp_gamma=args.comp_gamma,
            quantize_q=args.quantize_q,
            quantize_gg=args.quantize_gg,
            gg_bits=args.gg_bits,
            quantize_m=args.quantize_m,
            quantize_v=args.quantize_v,
            v_group_size=args.v_group_size,
        )
        logger.info(
            f"QClean: rank={args.rank} "
            f"(+{args.nystrom_oversample} oversample), "
            f"T={args.precondition_frequency}, "
            f"seed_interval={args.subspace_update_interval}, "
            f"compensation={args.compensation}, comp_gamma={args.comp_gamma}, "
            f"U-matrix quantization: {args.quantize_q} (8-bit), "
            f"Lam quantization: {args.quantize_gg} ({args.gg_bits}-bit), "
            f"M-moment quantization: {args.quantize_m} (8-bit), "
            f"V-moment quantization: {args.quantize_v} (8-bit)"
        )
        return [optimizer]

    else:
        raise ValueError(f"Unknown optimizer: {args.optimizer}")


# =============================================================================
# Main Training
# =============================================================================

def prune_old_checkpoints(save_dir, keep=2):
    """Delete all but the `keep` most recent `model_N/` directories under save_dir.

    Checkpoints here are ~3 GB apiece (model + optimizer, and the ambient
    compensation state alone is one fp32 (m, n) buffer per 2D parameter), while the
    Mila /home quota is 100 GB. A 1000-step run at --save_every 100 would write 10 of
    them and blow the quota around step 600, so the run would die for lack of disk
    after the expensive part is already done. Rotating keeps disk flat no matter how
    long the run or how tight --save_every is.

    `keep=2` rather than 1 deliberately: if the job is killed midway through writing a
    checkpoint, the newest directory is a torn one that `--continue_from` rejects
    (training_state.json is written last), so the previous one has to survive.

    Ordering is by the integer N, not lexicographic -- model_1000 sorts before
    model_200 as a string.
    """
    if keep < 1:
        return
    try:
        entries = []
        for name in os.listdir(save_dir):
            if not name.startswith("model_"):
                continue
            suffix = name[len("model_"):]
            if suffix.isdigit() and os.path.isdir(os.path.join(save_dir, name)):
                entries.append((int(suffix), name))
        for _, name in sorted(entries)[:-keep]:
            victim = os.path.join(save_dir, name)
            shutil.rmtree(victim, ignore_errors=True)
            logger.info(f"Pruned old checkpoint {victim}")
    except OSError as e:
        # Never let housekeeping take down a run that is otherwise fine.
        logger.warning(f"Could not prune old checkpoints in {save_dir}: {e}")


def load_checkpoint_weights(model, checkpoint_dir):
    from safetensors.torch import load_file
    safetensors_path = os.path.join(checkpoint_dir, "model.safetensors")
    index_path = os.path.join(checkpoint_dir, "model.safetensors.index.json")
    if os.path.exists(safetensors_path):
        state_dict = load_file(safetensors_path)
    elif os.path.exists(index_path):
        with open(index_path) as f:
            shards = sorted(set(json.load(f)["weight_map"].values()))
        state_dict = {}
        for shard in shards:
            state_dict.update(load_file(os.path.join(checkpoint_dir, shard)))
    else:
        state_dict = torch.load(os.path.join(checkpoint_dir, "pytorch_model.bin"),
                                map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)


def read_wandb_id(checkpoint_dir):
    for directory in (checkpoint_dir, os.path.dirname(os.path.normpath(checkpoint_dir))):
        path = os.path.join(directory, "wandb.json")
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f).get("wandb_id")
    return None


def get_rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def set_rng_state(rng):
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"].cpu())
    if rng.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in rng["cuda"]])


def main(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    # ---- Distributed / single-GPU setup ----
    if args.single_gpu:
        global_rank = 0
        local_rank = 0
        world_size = 1
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        if torch.cuda.is_available():
            torch.cuda.set_device(0)
    else:
        assert "LOCAL_RANK" in os.environ, "torchrun should set LOCAL_RANK"
        global_rank = int(os.environ['RANK'])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", rank=global_rank, world_size=world_size)
        device = f"cuda:{local_rank}"

    logger.info(f"Global rank {global_rank}, local rank {local_rank}, device: {device}")

    # ---- Gradient accumulation ----
    if args.total_batch_size is not None:
        if args.gradient_accumulation is None:
            assert args.total_batch_size % (args.batch_size * world_size) == 0, \
                "total_batch_size must be divisible by batch_size * world_size"
            args.gradient_accumulation = args.total_batch_size // (args.batch_size * world_size)
            assert args.gradient_accumulation > 0, "gradient_accumulation must be > 0"

    assert args.gradient_accumulation * args.batch_size * world_size == args.total_batch_size, \
        "gradient_accumulation * batch_size * world_size must equal total_batch_size"

    # Turn off logger for non-primary ranks
    if global_rank != 0:
        logger.remove()

    # ---- Resume counters ----
    global_step = 0
    update_step = 0
    tokens_seen = 0
    tokens_seen_before = 0
    resume_wandb_id = None
    if args.continue_from is not None:
        training_state_path = os.path.join(args.continue_from, "training_state.json")
        if not os.path.exists(training_state_path):
            raise FileNotFoundError(
                f"{training_state_path} is missing, so {args.continue_from} is an incomplete "
                f"checkpoint (the job was killed while writing it). Resume from an earlier one.")
        with open(training_state_path) as f:
            _old_state = json.load(f)
        global_step = _old_state["global_step"]
        update_step = _old_state["update_step"]
        tokens_seen = _old_state["tokens_seen"]
        tokens_seen_before = _old_state["tokens_seen_before"]
        logger.info(f"Resuming {args.continue_from} at update step {update_step} "
                    f"(global step {global_step}, tokens seen {tokens_seen}); "
                    f"{args.num_training_steps - update_step} update steps left")
        resume_wandb_id = read_wandb_id(args.continue_from)

    # ---- Wandb ----
    if global_rank == 0:
        visible_gpus = [d for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d.strip().isdigit()]
        gpu_device_ids = [int(d) for d in visible_gpus] or list(range(world_size))
        is_clean = args.optimizer == "clean"
        is_qclean = args.optimizer == "qclean"
        wandb.init(
            entity=args.wandb_entity,
            project=args.wandb_project,
            id=resume_wandb_id,
            resume="allow" if resume_wandb_id else None,
            settings=wandb.Settings(x_stats_gpu_device_ids=gpu_device_ids),
            name=f"{args.analysis_name}" + (
                "-q8+sr" if (is_qclean and args.quantize_q) else "") + (
                f"-gg{args.gg_bits}+sr" if (is_qclean and args.quantize_gg) else "") + (
                "-m8+sr" if (is_qclean and args.quantize_m) else "") + (
                "-v8" if (is_qclean and args.quantize_v) else "") + (
                f"-omega{args.subspace_update_interval}" if args.subspace_update_interval > 0 else "") + (
                "-nowarm" if (is_clean and args.nystrom_no_warm_start) else "") + (
                f"-pi{args.nystrom_power_iters}" if (is_clean and args.nystrom_power_iters != 1) else "") + (
                f"-rl{args.rank_l}-rr{args.rank_r}"
                if (is_clean and (args.rank_l, args.rank_r) != (args.rank, args.rank)) else "") + (
                "+plikemain" if (is_clean and args.comp_p_like_main) else "") + (
                "+mainlikep" if (is_clean and args.comp_main_like_p) else "") + (
                "+fullp" if (is_clean and args.comp_full_p) else "") + (
                "+reproj" if (is_clean and args.comp_reproject) else "") + (
                "+exacttransport" if (is_clean and args.comp_exact_transport) else ""),
        )
        logger.info(f"W&B team: {args.wandb_entity or '<default entity>'} | project: {args.wandb_project}")
        os.makedirs(args.save_dir, exist_ok=True)
        with open(os.path.join(args.save_dir, "wandb.json"), "w") as f:
            json.dump({"wandb_id": wandb.run.id}, f, indent=4)

    logger.info(f"Using dist with rank {global_rank} (only rank 0 will log)")
    logger.info("*" * 40)
    logger.info("Starting training with the arguments")
    for k, v in vars(args).items():
        logger.info(f"{k:30} {v}")
    logger.info("*" * 40)

    # ---- Data ----
    data = load_c4("train", args.data_dir)
    seed_for_shuffle = 42
    logger.info(f"Shuffling data with seed {seed_for_shuffle}")
    data = data.shuffle(seed=seed_for_shuffle)
    if not args.single_gpu:
        data = datasets.distributed.split_dataset_by_node(
            data, rank=global_rank, world_size=world_size,
        )

    tokenizer = AutoTokenizer.from_pretrained("yahma/llama-7b-hf", model_max_length=args.max_length)
    tokenizer.pad_token = tokenizer.eos_token

    def preprocess_batched(batch):
        batch = tokenizer(
            batch["text"],
            max_length=args.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        return batch

    dataset = PreprocessedIterableDataset(data, tokenizer, batch_size=args.batch_size,
                                         max_length=args.max_length,
                                         skip_batches=global_step)
    if global_step > 0:
        logger.info(f"Skipping the first {global_step} training batches already seen")
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=None, num_workers=args.workers)

    # ---- Model ----
    model_config = AutoConfig.from_pretrained(args.model_config)
    if args.use_hf_model:
        model = AutoModelForCausalLM.from_config(model_config)
    else:
        model = LlamaForCausalLM(model_config)

    if args.activation_checkpointing:
        model.gradient_checkpointing_enable()

    model.config.pad_token_id = tokenizer.eos_token_id
    model.config.eos_token_id = tokenizer.eos_token_id
    model.generation_config = GenerationConfig(
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    # ---- Move to device ----
    if args.dtype in ["bf16", "bfloat16"]:
        model = model.to(device=device, dtype=torch.bfloat16)
    else:
        model = model.to(device=device)

    if args.continue_from is not None:
        load_checkpoint_weights(model, args.continue_from)
        logger.info(f"Loaded model weights from {args.continue_from}")

    n_total_params = sum(p.numel() for p in model.parameters())
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    # ---- Wandb config ----
    run_config = dict(vars(args))
    run_config.update({
        "max_lr": run_config.pop("lr"),
        "total_params_M": n_total_params / 1_000_000,
        "dataset": "c4",
        "model": model_config.to_dict(),
        "world_size": world_size,
        "device": str(device),
    })
    if global_rank == 0:
        wandb.config.update(run_config, allow_val_change=True)
        wandb.save(os.path.abspath(__file__), policy="now")
        pbar = tqdm(total=args.num_training_steps - update_step, desc="Update steps", ncols=80)

    # ---- Log model info ----
    logger.info(f"\n{model}\n")
    logger.info(f"Total params:     {n_total_params / 1_000_000:.2f}M")
    logger.info(f"Trainable params: {sum(p.numel() for p in trainable_params) / 1_000_000:.2f}M")
    logger.info(f"Saving model to {args.save_dir} every {args.save_every} update steps")

    # ---- Build optimizers and schedulers ----
    optimizers = build_optimizers(model, args)
    schedulers = [
        training_utils.get_scheduler(
            optimizer=opt,
            scheduler_type=args.scheduler,
            num_training_steps=args.num_training_steps,
            warmup_steps=args.warmup_steps,
            min_lr_ratio=args.min_lr_ratio,
        )
        for opt in optimizers
    ]

    resume_rng = None
    if args.continue_from is not None:
        optimizer_checkpoint_path = os.path.join(args.continue_from, "optimizer.pt")
        checkpoint = torch.load(optimizer_checkpoint_path, map_location=device, weights_only=False)
        for i, opt in enumerate(optimizers):
            opt.load_state_dict(checkpoint[f"optimizer_{i}"])
        for i, sched in enumerate(schedulers):
            sched.load_state_dict(checkpoint[f"scheduler_{i}"])
        resume_rng = checkpoint.get("rng")
        logger.info(f"Restored optimizer and scheduler state from {optimizer_checkpoint_path}")
        del checkpoint
        gc.collect()

    # ---- DDP wrapping ----
    if not args.single_gpu:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            broadcast_buffers=False,
        )

    # ---- Training loop ----
    pad_idx = tokenizer.pad_token_id
    update_time = time.time()
    local_step = 0

    t_start = time.time()
    accum_loss = 0.0
    data_iterator = iter(dataloader)
    if resume_rng is not None:
        set_rng_state(resume_rng)

    for batch in data_iterator:

        global_step += 1
        local_step += 1

        if update_step >= args.num_training_steps:
            logger.info(f"Reached max number of update steps ({args.num_training_steps}). Stopping training.")
            print(f"Rank {global_rank} stopping training.")
            break

        batch = {k: v.to(device) for k, v in batch.items()}
        labels = batch["input_ids"].clone()
        labels[labels == pad_idx] = -100
        tokens_seen += (batch["input_ids"] != pad_idx).sum().item() * world_size

        loss = model(**batch, labels=labels).loss
        scaled_loss = loss / args.gradient_accumulation
        scaled_loss.backward()
        accum_loss += loss.detach() / args.gradient_accumulation

        if global_step % args.gradient_accumulation != 0:
            continue

        # ---- Update step ----

        _all_grads = [p.grad for p in trainable_params if p.grad is not None]
        _sq = [g.detach().float().norm(2) ** 2 for g in _all_grads]
        total_norm = torch.stack(_sq).sum().sqrt() if _sq else torch.tensor(0.0, device=device)
        if args.grad_clipping != 0.0 and total_norm > args.grad_clipping:
            clip_coef = args.grad_clipping / (total_norm + 1e-6)
            for g in _all_grads:
                g.detach().mul_(clip_coef)

        if global_rank == 0:
            pbar.update(1)

        for opt in optimizers:
            opt.step()
        for sched in schedulers:
            sched.step()
        for opt in optimizers:
            opt.zero_grad()

        update_step += 1
        update_time = time.time() - update_time

        # ---- Save checkpoint ----
        if local_step > args.gradient_accumulation and update_step % args.save_every == 0 and global_rank == 0:
            current_model_directory = f"{args.save_dir}/model_{update_step}"
            logger.info(f"Saving model and optimizer to {current_model_directory}, update step {update_step}")
            os.makedirs(args.save_dir, exist_ok=True)
            (model.module if hasattr(model, 'module') else model).save_pretrained(current_model_directory, max_shard_size='100GB')

            optimizer_checkpoint = {
                "update_step": update_step,
                "global_step": global_step,
                "config": run_config,
                "wandb": wandb.run.dir,
                "dtype": args.dtype,
                "rng": get_rng_state(),
            }
            for i, opt in enumerate(optimizers):
                optimizer_checkpoint[f"optimizer_{i}"] = opt.state_dict()
            for i, sched in enumerate(schedulers):
                optimizer_checkpoint[f"scheduler_{i}"] = sched.state_dict()
            torch.save(optimizer_checkpoint, f"{current_model_directory}/optimizer.pt")

            training_state_checkpoint = {
                "global_step": global_step,
                "update_step": update_step,
                "tokens_seen": tokens_seen,
                "tokens_seen_before": tokens_seen_before,
                "update_time": update_time,
            }
            with open(f"{current_model_directory}/training_state.json", "w") as f:
                json.dump(training_state_checkpoint, f, indent=4)

            # Only now that training_state.json exists is this checkpoint resumable,
            # so prune after the write, never before it.
            prune_old_checkpoints(args.save_dir, keep=args.keep_checkpoints)

        # ---- Evaluation ----
        if update_step % args.eval_every == 0:
            logger.info(f"Performing evaluation at step {update_step}")
            total_loss, evaluated_on_tokens = evaluate_model(
                model, preprocess_batched, pad_idx,
                global_rank, world_size, device, args.batch_size, args.single_gpu,
                args.data_dir,
            )
            if global_rank == 0:
                import math
                eval_ppl = math.exp(min(total_loss, 20))
                wandb.log({
                    "eval/loss": total_loss,
                    "eval/perplexity": eval_ppl,
                    "eval/tokens": evaluated_on_tokens,
                }, step=update_step)
            logger.info(f"Eval loss at step {update_step}: {total_loss}")

        # ---- Logging ----
        lr = optimizers[0].param_groups[0]["lr"]
        tokens_in_update = tokens_seen - tokens_seen_before
        tokens_seen_before = tokens_seen
        batches_in_update = args.gradient_accumulation * world_size

        if global_rank == 0:
            import math
            train_ppl = math.exp(min(accum_loss.item(), 20))

            wandb.log({
                # Training metrics
                "train/loss": accum_loss.item(),
                "train/perplexity": train_ppl,
                "train/lr": lr,
                "train/grad_norm": total_norm.item(),
                "train/update_step": update_step,
                "train/tokens_seen": tokens_seen,
                # Throughput
                "throughput/tokens_per_sec": tokens_in_update / update_time,
                "throughput/examples_per_sec": args.total_batch_size / update_time,
                "throughput/batches_per_sec": batches_in_update / update_time,
            }, step=update_step)

        accum_loss = 0.0
        update_time = time.time()  # reset timer for next update-step throughput window



    # ---- End of training loop ----
    print()
    print('=' * 100)
    print(f'Training took {time.time() - t_start:.1f}s')
    print('=' * 100)

    logger.info("Training finished")
    if global_rank == 0:
        pbar.close()

    # Save final model
    current_model_directory = f"{args.save_dir}/model_{update_step}"
    if global_rank == 0 and not os.path.exists(current_model_directory):
        logger.info(f"Saving model and optimizer to {current_model_directory}, update step {update_step}")
        os.makedirs(args.save_dir, exist_ok=True)
        (model.module if hasattr(model, 'module') else model).save_pretrained(current_model_directory, max_shard_size='100GB')

        optimizer_checkpoint = {
            "update_step": update_step,
            "global_step": global_step,
            "config": run_config,
            "wandb": wandb.run.dir,
            "dtype": args.dtype,
            "rng": get_rng_state(),
        }
        for i, opt in enumerate(optimizers):
            optimizer_checkpoint[f"optimizer_{i}"] = opt.state_dict()
        for i, sched in enumerate(schedulers):
            optimizer_checkpoint[f"scheduler_{i}"] = sched.state_dict()
        torch.save(optimizer_checkpoint, f"{current_model_directory}/optimizer.pt")

        training_state_checkpoint = {
            "global_step": global_step,
            "update_step": update_step,
            "tokens_seen": tokens_seen,
            "tokens_seen_before": tokens_seen_before,
            "update_time": update_time,
        }
        with open(f"{current_model_directory}/training_state.json", "w") as f:
            json.dump(training_state_checkpoint, f, indent=4)

    # ---- Final evaluation ----
    logger.info("Running final evaluation")
    model.eval()
    del loss, optimizers, schedulers
    gc.collect()
    torch.cuda.empty_cache()

    total_loss, evaluated_on_tokens = evaluate_model(
        model, preprocess_batched, pad_idx,
        global_rank, world_size, device, args.batch_size, args.single_gpu,
        args.data_dir,
    )

    if global_rank == 0:
        wandb.log({
            "final_eval_loss": total_loss,
            "final_eval_tokens": evaluated_on_tokens,
        }, step=update_step)
        logger.info(f"Final eval loss: {total_loss}")

    logger.info("Script finished successfully")
    print(f"Rank {global_rank} finished successfully")


if __name__ == "__main__":
    print("Starting script")
    args = parse_args(None)
    main(args)