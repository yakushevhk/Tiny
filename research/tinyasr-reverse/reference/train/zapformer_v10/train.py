import time
import os
#!/usr/bin/env python3
# Copyright    2021-2023  Xiaomi Corp.        (authors: Amir Hussein
#                                                       Fangjun Kuang,
#                                                       Wei Kang,
#                                                       Mingshuang Luo,
#                                                       Zengwei Yao,
#                                                       Daniel Povey)
#
# See ../../../../LICENSE for clarification regarding multiple authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Usage:

export CUDA_VISIBLE_DEVICES="0,1,2,3"

# For non-streaming model training:
./zipformer/train.py \
  --world-size 4 \
  --num-epochs 30 \
  --start-epoch 1 \
  --use-fp16 1 \
  --exp-dir zipformer/exp \
  --full-libri 1 \
  --max-duration 1000

# For streaming model training:
./zipformer/train.py \
  --world-size 4 \
  --num-epochs 30 \
  --start-epoch 1 \
  --use-fp16 1 \
  --exp-dir zipformer/exp \
  --causal 1 \
  --full-libri 1 \
  --max-duration 1000

It supports training with:
  - transducer loss (default)
  - ctc loss
  - attention decoder loss
  - cr-ctc loss (should use half the max-duration compared to regular ctc)
"""


import argparse
import sys
import collections
import copy
import logging
import warnings
from pathlib import Path
from shutil import copyfile
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple, Union

import k2
import optim
import sentencepiece as spm
import torch

if TYPE_CHECKING:
    from torch.amp import GradScaler

import torch.multiprocessing as mp
import torch.nn as nn
from asr_datamodule import LibriSpeechAsrDataModule
from attention_decoder import AttentionDecoderModel
from decoder import Decoder
from joiner import Joiner
from lhotse.cut import Cut
from lhotse.dataset import SpecAugment
from lhotse.dataset.sampling.base import CutSampler
from lhotse.utils import fix_random_seed
from model import AsrModel
from optim import Eden, ScaledAdam
from scaling import ScheduledFloat
from subsampling import Conv2dSubsampling
from torch import Tensor
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.tensorboard import SummaryWriter
from zipformer import Zipformer2

from icefall import diagnostics
from icefall.checkpoint import load_checkpoint, remove_checkpoints
from icefall.checkpoint import save_checkpoint as save_checkpoint_impl
from icefall.checkpoint import (
    save_checkpoint_with_global_batch_idx,
    update_averaged_model,
)
from icefall.dist import cleanup_dist, setup_dist
from icefall.env import get_env_info
from icefall.err import raise_grad_scale_is_too_small_error
from icefall.hooks import register_inf_check_hooks
from icefall.utils import (
    AttributeDict,
    MetricsTracker,
    create_grad_scaler,
    get_parameter_groups_with_lrs,
    setup_logger,
    str2bool,
    torch_autocast,
)

LRSchedulerType = Union[torch.optim.lr_scheduler._LRScheduler, optim.LRScheduler]


def get_adjusted_batch_count(params: AttributeDict) -> float:
    # returns the number of batches we would have used so far if we had used the reference
    # duration.  This is for purposes of set_batch_count().
    return (
        params.batch_idx_train
        * (params.max_duration * params.world_size)
        / params.ref_duration
    )


def set_batch_count(model: Union[nn.Module, DDP], batch_count: float) -> None:
    if isinstance(model, DDP):
        # get underlying nn.Module
        model = model.module
    for name, module in model.named_modules():
        if hasattr(module, "batch_count"):
            module.batch_count = batch_count
        if hasattr(module, "name"):
            module.name = name


def add_model_arguments(parser: argparse.ArgumentParser):
    parser.add_argument(
        "--num-encoder-layers",
        type=str,
        default="2,2,3,4,3,2",
        help="Number of zipformer encoder layers per stack, comma separated.",
    )

    parser.add_argument(
        "--downsampling-factor",
        type=str,
        default="1,2,4,8,4,2",
        help="Downsampling factor for each stack of encoder layers.",
    )

    parser.add_argument(
        "--feedforward-dim",
        type=str,
        default="512,768,1024,1536,1024,768",
        help="Feedforward dimension of the zipformer encoder layers, per stack, comma separated.",
    )

    parser.add_argument(
        "--num-heads",
        type=str,
        default="4,4,4,8,4,4",
        help="Number of attention heads in the zipformer encoder layers: a single int or comma-separated list.",
    )

    parser.add_argument(
        "--encoder-dim",
        type=str,
        default="192,256,384,512,384,256",
        help="Embedding dimension in encoder stacks: a single int or comma-separated list.",
    )

    parser.add_argument(
        "--query-head-dim",
        type=str,
        default="32",
        help="Query/key dimension per head in encoder stacks: a single int or comma-separated list.",
    )

    parser.add_argument(
        "--value-head-dim",
        type=str,
        default="12",
        help="Value dimension per head in encoder stacks: a single int or comma-separated list.",
    )

    parser.add_argument(
        "--pos-head-dim",
        type=str,
        default="4",
        help="Positional-encoding dimension per head in encoder stacks: a single int or comma-separated list.",
    )

    parser.add_argument(
        "--pos-dim",
        type=int,
        default="48",
        help="Positional-encoding embedding dimension",
    )

    parser.add_argument(
        "--encoder-unmasked-dim",
        type=str,
        default="192,192,256,256,256,192",
        help="Unmasked dimensions in the encoders, relates to augmentation during training.  "
        "A single int or comma-separated list.  Must be <= each corresponding encoder_dim.",
    )

    parser.add_argument(
        "--cnn-module-kernel",
        type=str,
        default="31,31,15,15,15,31",
        help="Sizes of convolutional kernels in convolution modules in each encoder stack: "
        "a single int or comma-separated list.",
    )

    parser.add_argument(
        "--decoder-dim",
        type=int,
        default=512,
        help="Embedding dimension in the decoder model.",
    )

    parser.add_argument(
        "--joiner-dim",
        type=int,
        default=512,
        help="""Dimension used in the joiner model.
        Outputs from the encoder and decoder model are projected
        to this dimension before adding.
        """,
    )

    parser.add_argument(
        "--attention-decoder-dim",
        type=int,
        default=512,
        help="""Dimension used in the attention decoder""",
    )

    parser.add_argument(
        "--attention-decoder-num-layers",
        type=int,
        default=6,
        help="""Number of transformer layers used in attention decoder""",
    )

    parser.add_argument(
        "--attention-decoder-attention-dim",
        type=int,
        default=512,
        help="""Attention dimension used in attention decoder""",
    )

    parser.add_argument(
        "--attention-decoder-num-heads",
        type=int,
        default=8,
        help="""Number of attention heads used in attention decoder""",
    )

    parser.add_argument(
        "--attention-decoder-feedforward-dim",
        type=int,
        default=2048,
        help="""Feedforward dimension used in attention decoder""",
    )

    parser.add_argument(
        "--causal",
        type=str2bool,
        default=False,
        help="If True, use causal version of model.",
    )

    parser.add_argument(
        "--chunk-size",
        type=str,
        default="16,32,64,-1",
        help="Chunk sizes (at 50Hz frame rate) will be chosen randomly from this list during training. "
        " Must be just -1 if --causal=False",
    )

    parser.add_argument(
        "--left-context-frames",
        type=str,
        default="64,128,256,-1",
        help="Maximum left-contexts for causal training, measured in frames which will "
        "be converted to a number of chunks.  If splitting into chunks, "
        "chunk left-context frames will be chosen randomly from this list; else not relevant.",
    )

    parser.add_argument(
        "--use-transducer",
        type=str2bool,
        default=True,
        help="If True, use Transducer head.",
    )

    parser.add_argument(
        "--use-ctc",
        type=str2bool,
        default=False,
        help="If True, use CTC head.",
    )

    parser.add_argument(
        "--use-attention-decoder",
        type=str2bool,
        default=False,
        help="If True, use attention-decoder head.",
    )

    parser.add_argument(
        "--use-cr-ctc",
        type=str2bool,
        default=False,
        help="If True, use consistency-regularized CTC.",
    )


def get_parser():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        "--world-size",
        type=int,
        default=1,
        help="Number of GPUs for DDP training.",
    )

    parser.add_argument(
        "--master-port",
        type=int,
        default=12354,
        help="Master port to use for DDP training.",
    )

    parser.add_argument(
        "--tensorboard",
        type=str2bool,
        default=True,
        help="Should various information be logged in tensorboard.",
    )

    parser.add_argument(
        "--num-epochs",
        type=int,
        default=30,
        help="Number of epochs to train.",
    )

    parser.add_argument(
        "--start-epoch",
        type=int,
        default=1,
        help="""Resume training from this epoch. It should be positive.
        If larger than 1, it will load checkpoint from
        exp-dir/epoch-{start_epoch-1}.pt
        """,
    )

    parser.add_argument(
        "--start-batch",
        type=int,
        default=0,
        help="""If positive, --start-epoch is ignored and
        it loads the checkpoint from exp-dir/checkpoint-{start_batch}.pt
        """,
    )

    parser.add_argument(
        "--exp-dir",
        type=str,
        default="zipformer/exp",
        help="""The experiment dir.
        It specifies the directory where all training related
        files, e.g., checkpoints, log, etc, are saved
        """,
    )

    parser.add_argument(
        "--bpe-model",
        type=str,
        default="data/lang_bpe_500/bpe.model",
        help="Path to the BPE model",
    )

    parser.add_argument(
        "--base-lr", type=float, default=0.045, help="The base learning rate."
    )

    parser.add_argument(
        "--lr-batches",
        type=float,
        default=7500,
        help="""Number of steps that affects how rapidly the learning rate
        decreases. We suggest not to change this.""",
    )

    parser.add_argument(
        "--lr-epochs",
        type=float,
        default=3.5,
        help="""Number of epochs that affects how rapidly the learning rate decreases.
        """,
    )

    parser.add_argument(
        "--ref-duration",
        type=float,
        default=600,
        help="Reference batch duration for purposes of adjusting batch counts for setting various "
        "schedules inside the model",
    )

    parser.add_argument(
        "--context-size",
        type=int,
        default=2,
        help="The context size in the decoder. 1 means bigram; 2 means tri-gram",
    )

    parser.add_argument(
        "--prune-range",
        type=int,
        default=5,
        help="The prune range for rnnt loss, it means how many symbols(context)"
        "we are using to compute the loss",
    )

    parser.add_argument(
        "--lm-scale",
        type=float,
        default=0.25,
        help="The scale to smooth the loss with lm "
        "(output of prediction network) part.",
    )

    parser.add_argument(
        "--am-scale",
        type=float,
        default=0.0,
        help="The scale to smooth the loss with am (output of encoder network) part.",
    )

    parser.add_argument(
        "--simple-loss-scale",
        type=float,
        default=0.5,
        help="To get pruning ranges, we will calculate a simple version"
        "loss(joiner is just addition), this simple loss also uses for"
        "training (as a regularization item). We will scale the simple loss"
        "with this parameter before adding to the final loss.",
    )

    parser.add_argument(
        "--ctc-loss-scale",
        type=float,
        default=0.2,
        help="Scale for CTC loss.",
    )

    parser.add_argument(
        "--cr-loss-scale",
        type=float,
        default=0.2,
        help="Scale for consistency-regularization loss.",
    )

    parser.add_argument(
        "--time-mask-ratio",
        type=float,
        default=2.5,
        help="When using cr-ctc, we increase the amount of time-masking in SpecAugment.",
    )

    parser.add_argument(
        "--attention-decoder-loss-scale",
        type=float,
        default=0.8,
        help="Scale for attention-decoder loss.",
    )

    parser.add_argument("--v5-tok-dir", type=str, default="")
    parser.add_argument("--v5-init", type=str, default="", help="pretrained checkpoint (tensors only) for the encoder")
    parser.add_argument("--v5-mix", type=str, default="", help="json {cuts file: weight}")
    parser.add_argument("--v5-valid", type=str, default="")
    parser.add_argument("--v5-steps-per-epoch", type=int, default=4000, help="virtual epoch length (LR schedule)")
    parser.add_argument("--v5-max-steps", type=int, default=0)
    parser.add_argument("--v5-max-dur", type=float, default=30.0)
    parser.add_argument("--v5-cooldown", type=str, default="", help="START,STEPS,FINAL_LR: from batch START move the LR linearly to FINAL_LR over STEPS batches (v5.2)")
    parser.add_argument("--qat-scheme", type=str, default="", help="Fake-quantize shipped weights "
                        "with straight-through gradients; scheme syntax of fake_quant.py, e.g. all=4g64,join=8,dec=8,embed=8")
    parser.add_argument("--lstm-hidden", type=int, default=0, help="v7: hybrid LSTM decoder size (0 = stateless only)")
    parser.add_argument("--dec-conv2-k", type=int, default=0, help="2nd-layer causal gated Conv1d kernel size (0 = off; e.g. 4 with context-size=6)")
    parser.add_argument("--dec-conv2-lr-scale", type=float, default=2.0, help="LR multiplier for dec_conv2 branch")
    parser.add_argument("--v9-manual-gc", type=int, default=0, help="v9: N > 0 = freeze GC after setup, collect every N steps")
    parser.add_argument("--v9-ddp-static", type=int, default=0, help="v9: 1 = DDP without find_unused_parameters")
    parser.add_argument("--v9-compile-fq", type=int, default=0, help="v9: 1 = torch.compile the QAT fake-quant")
    parser.add_argument("--zap-compile-enc", type=int, default=0, help="v10: 1 = per-layer torch.compile(default, dynamic=True) on ZapformerEncoderLayer (1.53x faster, -8.8GB VRAM)")
    parser.add_argument("--v9-rank-shard", type=int, default=0, help="v9: 1 = each rank samples its own shard of the data (no duplicated sampling)")
    parser.add_argument("--v5-distill-every", type=int, default=1, help="v9: run the distillation teacher every N steps (weight x N)")
    parser.add_argument("--tdt-durations", type=str, default="", help="v8: TDT durations, e.g. 0,1,2,3,4 (empty = RNN-T)")
    parser.add_argument("--tdt-sigma", type=float, default=0.05, help="v8: TDT logit under-normalization (paper: 0.05)")
    parser.add_argument("--tdt-simple-scale", type=float, default=0.0, help="v8: weight of the simple RNN-T loss next to TDT (0 = off)")
    parser.add_argument("--tdt-budget", type=float, default=6.0e8, help="v8: max logits elements per checkpointed joiner chunk")
    parser.add_argument("--tdt-prune-range", type=int, default=0, help="pruned TDT s_range (e.g. 10); 0=full unpruned TDT")
    parser.add_argument("--tdt-lr-scale", type=float, default=20.0, help="v8: LR multiplier of the new duration head")
    parser.add_argument("--tdt-joiner-lr-scale", type=float, default=5.0, help="v8: LR multiplier of the joiner (token head + projections)")
    parser.add_argument("--lstm-lr-scale", type=float, default=20.0, help="v7: LR multiplier of the LSTM branch")
    parser.add_argument("--lstm-gate-lr-scale", type=float, default=0.0, help="v7: LR multiplier of the gate scalar (0 = --lstm-lr-scale; v7q: at x20 it dominated the grad norm)")
    parser.add_argument("--v5-distill", type=int, default=0, help="keep a frozen copy of the starting model; pull the encoder output of --v5-distill-langs utterances towards it (v5.3)")
    parser.add_argument("--v5-distill-weight", type=float, default=1.0, help="weight of the distillation term (summed over frames, like the RNN-T loss)")
    parser.add_argument("--v5-distill-langs", type=str, default="ru,uk")
    parser.add_argument("--v5-lr-scale", type=float, default=1.0, help="scale of the Eden LR under --v5-cooldown (v5.3: continue a cooled-down model at a lower peak)")
    parser.add_argument("--v5-pad-end", type=str, default="", help="P,MIN,MAX,NOISE_DIR: with probability P append MIN..MAX s of quiet noise (NOISE_DIR/*.wav) after a clip, so <eou> is learnt with the silence that follows speech on device (v5.7)")
    parser.add_argument("--v5-strip-ellipsis", type=int, default=0, help="drop trailing ellipsis (...) from training labels for mid-sentence clip cuts")
    parser.add_argument("--lab-strip-pnc", type=int, default=0, help="strip punctuation & lowercase labels")
    parser.add_argument("--lab-cmvn", type=int, default=0, help="apply per-bin CMVN on fbank")
    parser.add_argument("--lab-muon", type=int, default=0, help="use Muon on 2D encoder Linear weights")
    parser.add_argument("--lab-vq-scheme", type=str, default="", help="4D-VQ QAT scheme: vq20m_a or vq20m_b")
    parser.add_argument("--lab-ctxjoin", type=int, default=0, help="Boundary-context conv + multiplicative gated joiner + lang FiLM")
    parser.add_argument("--lab-recyc", type=int, default=0, help="Self-conditioned 2-pass deliberation inside same Zipformer2 encoder")
    parser.add_argument("--use-zapformer", type=int, default=1, help="Use upstream Zapformer encoder + ZapConv2dSubsampling")
    parser.add_argument("--zap-aux-loss-scale", type=float, default=0.05, help="Zapformer auxiliary cosine loss scale")
    parser.add_argument("--zap-feedforward-multiple", type=str, default="4,4,3,4", help="Zapformer feedforward multiple per stack")
    parser.add_argument("--lang-dec", type=int, default=1, help="Per-language decoder conditioning vector")
    parser.add_argument("--lang-lr-scale", type=float, default=2.0, help="LR multiplier for lang_embed and lang_dec")
    parser.add_argument("--lab-muon-ratio", type=float, default=0.45, help="Muon LR ratio")
    parser.add_argument("--lab-unet-bridge", type=int, default=0, help="Zipformer2 U-Net un-truncation bridges + 25Hz cross-scale SwiGLU mixer + lang_dec")
    parser.add_argument("--lab-convglu", type=int, default=0, help="Zipformer3: fuse ConvModule1+2 into FFN2+3 as ConvGLU")
    parser.add_argument("--lab-shared-ffn", type=int, default=0, help="Zipformer3: cross-layer shared FFN/ConvGLU across stacks 1..5 with rank-24 LoRA")

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="The seed for random generators intended for reproducibility",
    )

    parser.add_argument(
        "--print-diagnostics",
        type=str2bool,
        default=False,
        help="Accumulate stats on activations, print them and exit.",
    )

    parser.add_argument(
        "--inf-check",
        type=str2bool,
        default=False,
        help="Add hooks to check for infinite module outputs and gradients.",
    )

    parser.add_argument(
        "--save-every-n",
        type=int,
        default=4000,
        help="""Save checkpoint after processing this number of batches"
        periodically. We save checkpoint to exp-dir/ whenever
        params.batch_idx_train % save_every_n == 0. The checkpoint filename
        has the form: f'exp-dir/checkpoint-{params.batch_idx_train}.pt'
        Note: It also saves checkpoint to `exp-dir/epoch-xxx.pt` at the
        end of each epoch where `xxx` is the epoch number counting from 1.
        """,
    )

    parser.add_argument(
        "--keep-last-k",
        type=int,
        default=30,
        help="""Only keep this number of checkpoints on disk.
        For instance, if it is 3, there are only 3 checkpoints
        in the exp-dir with filenames `checkpoint-xxx.pt`.
        It does not affect checkpoints with name `epoch-xxx.pt`.
        """,
    )

    parser.add_argument(
        "--average-period",
        type=int,
        default=200,
        help="""Update the averaged model, namely `model_avg`, after processing
        this number of batches. `model_avg` is a separate version of model,
        in which each floating-point parameter is the average of all the
        parameters from the start of training. Each time we take the average,
        we do: `model_avg = model * (average_period / batch_idx_train) +
            model_avg * ((batch_idx_train - average_period) / batch_idx_train)`.
        """,
    )

    parser.add_argument(
        "--use-fp16",
        type=str2bool,
        default=False,
        help="Whether to use half precision training.",
    )

    parser.add_argument(
        "--use-bf16",
        type=str2bool,
        default=False,
        help="Whether to use bf16 in AMP.",
    )

    add_model_arguments(parser)

    return parser


def get_params() -> AttributeDict:
    """Return a dict containing training parameters.

    All training related parameters that are not passed from the commandline
    are saved in the variable `params`.

    Commandline options are merged into `params` after they are parsed, so
    you can also access them via `params`.

    Explanation of options saved in `params`:

        - best_train_loss: Best training loss so far. It is used to select
                           the model that has the lowest training loss. It is
                           updated during the training.

        - best_valid_loss: Best validation loss so far. It is used to select
                           the model that has the lowest validation loss. It is
                           updated during the training.

        - best_train_epoch: It is the epoch that has the best training loss.

        - best_valid_epoch: It is the epoch that has the best validation loss.

        - batch_idx_train: Used to writing statistics to tensorboard. It
                           contains number of batches trained so far across
                           epochs.

        - log_interval:  Print training loss if batch_idx % log_interval` is 0

        - reset_interval: Reset statistics if batch_idx % reset_interval is 0

        - valid_interval:  Run validation if batch_idx % valid_interval is 0

        - feature_dim: The model input dim. It has to match the one used
                       in computing features.

        - subsampling_factor:  The subsampling factor for the model.

        - warm_step: The warmup period that dictates the decay of the
              scale on "simple" (un-pruned) loss.
    """
    params = AttributeDict(
        {
            "best_train_loss": float("inf"),
            "best_valid_loss": float("inf"),
            "best_train_epoch": -1,
            "best_valid_epoch": -1,
            "batch_idx_train": 0,
            "log_interval": 50,
            "reset_interval": 200,
            "valid_interval": 3000,  # For the 100h subset, use 800
            # parameters for zipformer
            "feature_dim": 80,
            "subsampling_factor": 4,  # not passed in, this is fixed.
            # parameters for attention-decoder
            "ignore_id": -1,
            "label_smoothing": 0.1,
            "warm_step": 2000,
            "env_info": get_env_info(),
        }
    )

    return params


def _to_int_tuple(s: str):
    return tuple(map(int, s.split(",")))


def get_encoder_embed(params: AttributeDict) -> nn.Module:
    if getattr(params, "use_zapformer", 0):
        from zap_subsampling import Conv2dSubsampling as ZapConv2dSubsampling
        return ZapConv2dSubsampling(
            in_channels=params.feature_dim,
            out_channels=_to_int_tuple(params.encoder_dim)[0],
        )
    encoder_embed = Conv2dSubsampling(
        in_channels=params.feature_dim,
        out_channels=_to_int_tuple(params.encoder_dim)[0],
        dropout=ScheduledFloat((0.0, 0.3), (20000.0, 0.1)),
    )
    return encoder_embed


def get_encoder_model(params: AttributeDict) -> nn.Module:
    if getattr(params, "use_zapformer", 0):
        from zapformer import Zapformer
        return Zapformer(
            input_dim=_to_int_tuple(params.encoder_dim)[0],
            output_downsampling_factor=2,
            downsampling_factor=_to_int_tuple(params.downsampling_factor),
            num_encoder_layers=_to_int_tuple(params.num_encoder_layers),
            encoder_dim=_to_int_tuple(params.encoder_dim),
            query_head_dim=_to_int_tuple(params.query_head_dim),
            value_head_dim=_to_int_tuple(params.value_head_dim),
            pos_head_dim=_to_int_tuple(params.pos_head_dim),
            num_heads=_to_int_tuple(params.num_heads),
            feedforward_multiple=_to_int_tuple(params.zap_feedforward_multiple),
            conv_params=_to_int_tuple(params.cnn_module_kernel),
            causal=params.causal,
            chunk_size=_to_int_tuple(params.chunk_size),
            left_context_frames=_to_int_tuple(params.left_context_frames),
        )
    encoder = Zipformer2(
        output_downsampling_factor=2,
        downsampling_factor=_to_int_tuple(params.downsampling_factor),
        num_encoder_layers=_to_int_tuple(params.num_encoder_layers),
        encoder_dim=_to_int_tuple(params.encoder_dim),
        encoder_unmasked_dim=_to_int_tuple(params.encoder_unmasked_dim),
        query_head_dim=_to_int_tuple(params.query_head_dim),
        pos_head_dim=_to_int_tuple(params.pos_head_dim),
        value_head_dim=_to_int_tuple(params.value_head_dim),
        pos_dim=params.pos_dim,
        num_heads=_to_int_tuple(params.num_heads),
        feedforward_dim=_to_int_tuple(params.feedforward_dim),
        cnn_module_kernel=_to_int_tuple(params.cnn_module_kernel),
        dropout=ScheduledFloat((0.0, 0.3), (20000.0, 0.1)),
        warmup_batches=4000.0,
        causal=params.causal,
        chunk_size=_to_int_tuple(params.chunk_size),
        left_context_frames=_to_int_tuple(params.left_context_frames),
    )
    return encoder


def get_decoder_model(params: AttributeDict) -> nn.Module:
    decoder = Decoder(
        vocab_size=params.vocab_size,
        decoder_dim=params.decoder_dim,
        blank_id=params.blank_id,
        context_size=params.context_size,
        lstm_hidden=params.lstm_hidden,
        dec_conv2_k=getattr(params, "dec_conv2_k", 0),
    )
    if getattr(params, "dec_conv2_k", 0) > 1:
        s = getattr(params, "dec_conv2_lr_scale", 2.0)
        decoder.conv2_dw.lr_scale = decoder.conv2_in.lr_scale = decoder.conv2_out.lr_scale = s
        decoder.conv2_gate.lr_scale = s
    if params.lstm_hidden:  # fine-tunes run at ~1e-4; new weights need more (ScaledAdam steps scale with the weights)
        decoder.lstm.lr_scale = decoder.lstm_proj.lr_scale = params.lstm_lr_scale
        decoder.lstm_gate_m.lr_scale = params.lstm_gate_lr_scale or params.lstm_lr_scale
    return decoder


def get_joiner_model(params: AttributeDict) -> nn.Module:
    joiner = Joiner(
        encoder_dim=max(_to_int_tuple(params.encoder_dim)),
        decoder_dim=params.decoder_dim,
        joiner_dim=params.joiner_dim,
        vocab_size=params.vocab_size,
        num_durations=len(params.tdt_durations.split(",")) if getattr(params, "tdt_durations", "") else 0,
    )
    if getattr(params, "tdt_durations", ""):  # scales multiply down the module tree (icefall get_parameter_groups_with_lrs)
        joiner.lr_scale = params.tdt_joiner_lr_scale  # the whole joiner learns the new TDT objective
        joiner.duration_linear.lr_scale = params.tdt_lr_scale / params.tdt_joiner_lr_scale  # overall x tdt_lr_scale
    return joiner


def get_attention_decoder_model(params: AttributeDict) -> nn.Module:
    decoder = AttentionDecoderModel(
        vocab_size=params.vocab_size,
        decoder_dim=params.attention_decoder_dim,
        num_decoder_layers=params.attention_decoder_num_layers,
        attention_dim=params.attention_decoder_attention_dim,
        num_heads=params.attention_decoder_num_heads,
        feedforward_dim=params.attention_decoder_feedforward_dim,
        memory_dim=max(_to_int_tuple(params.encoder_dim)),
        sos_id=params.sos_id,
        eos_id=params.eos_id,
        ignore_id=params.ignore_id,
        label_smoothing=params.label_smoothing,
    )
    return decoder


def get_model(params: AttributeDict) -> nn.Module:
    assert params.use_transducer or params.use_ctc, (
        f"At least one of them should be True, "
        f"but got params.use_transducer={params.use_transducer}, "
        f"params.use_ctc={params.use_ctc}"
    )

    encoder_embed = get_encoder_embed(params)
    encoder = get_encoder_model(params)

    if params.use_transducer:
        decoder = get_decoder_model(params)
        joiner = get_joiner_model(params)
    else:
        decoder = None
        joiner = None

    if params.use_attention_decoder:
        attention_decoder = get_attention_decoder_model(params)
    else:
        attention_decoder = None

    model = AsrModel(
        encoder_embed=encoder_embed,
        encoder=encoder,
        decoder=decoder,
        joiner=joiner,
        attention_decoder=attention_decoder,
        encoder_dim=max(_to_int_tuple(params.encoder_dim)),
        decoder_dim=params.decoder_dim,
        vocab_size=params.vocab_size,
        use_transducer=params.use_transducer,
        use_ctc=params.use_ctc,
        use_attention_decoder=params.use_attention_decoder,
    )
    if getattr(params, "tdt_durations", ""):  # v8
        model.tdt_durations = [int(x) for x in params.tdt_durations.split(",")]
        model.tdt_sigma, model.tdt_simple_scale, model.tdt_budget = params.tdt_sigma, params.tdt_simple_scale, params.tdt_budget
        model.tdt_prune_range = getattr(params, "tdt_prune_range", 0)
        _tdt_dir = os.path.join(os.environ.get("TRAINING_ROOT", str(Path(__file__).resolve().parents[1] / "support")), "tdt")
        if _tdt_dir not in sys.path:
            sys.path.insert(0, _tdt_dir)
    return model


def get_spec_augment(params: AttributeDict) -> SpecAugment:
    num_frame_masks = int(10 * params.time_mask_ratio)
    max_frames_mask_fraction = 0.15 * params.time_mask_ratio
    logging.info(
        f"num_frame_masks: {num_frame_masks}, "
        f"max_frames_mask_fraction: {max_frames_mask_fraction}"
    )
    spec_augment = SpecAugment(
        time_warp_factor=0,  # Do time warping in model.py
        num_frame_masks=num_frame_masks,  # default: 10
        features_mask_size=27,
        num_feature_masks=2,
        frames_mask_size=100,
        max_frames_mask_fraction=max_frames_mask_fraction,  # default: 0.15
    )
    return spec_augment


def load_checkpoint_if_available(
    params: AttributeDict,
    model: nn.Module,
    model_avg: nn.Module = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[LRSchedulerType] = None,
) -> Optional[Dict[str, Any]]:
    """Load checkpoint from file.

    If params.start_batch is positive, it will load the checkpoint from
    `params.exp_dir/checkpoint-{params.start_batch}.pt`. Otherwise, if
    params.start_epoch is larger than 1, it will load the checkpoint from
    `params.start_epoch - 1`.

    Apart from loading state dict for `model` and `optimizer` it also updates
    `best_train_epoch`, `best_train_loss`, `best_valid_epoch`,
    and `best_valid_loss` in `params`.

    Args:
      params:
        The return value of :func:`get_params`.
      model:
        The training model.
      model_avg:
        The stored model averaged from the start of training.
      optimizer:
        The optimizer that we are using.
      scheduler:
        The scheduler that we are using.
    Returns:
      Return a dict containing previously saved training info.
    """
    if params.start_batch > 0:
        filename = params.exp_dir / f"checkpoint-{params.start_batch}.pt"
    elif params.start_epoch > 1:
        filename = params.exp_dir / f"epoch-{params.start_epoch-1}.pt"
    else:
        return None

    if not filename.is_file() and getattr(params, "v5_init", ""):
        params.batch_idx_train = params.start_batch
        return None
    assert filename.is_file(), f"{filename} does not exist!"

    saved_params = load_checkpoint(
        filename,
        model=model,
        model_avg=model_avg,
        optimizer=optimizer,
        scheduler=scheduler,
    )

    keys = [
        "best_train_epoch",
        "best_valid_epoch",
        "batch_idx_train",
        "best_train_loss",
        "best_valid_loss",
    ]
    for k in keys:
        params[k] = saved_params[k]

    if params.start_batch > 0:
        if "cur_epoch" in saved_params:
            params["start_epoch"] = saved_params["cur_epoch"]

    return saved_params


def save_checkpoint(
    params: AttributeDict,
    model: Union[nn.Module, DDP],
    model_avg: Optional[nn.Module] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[LRSchedulerType] = None,
    sampler: Optional[CutSampler] = None,
    scaler: Optional["GradScaler"] = None,
    rank: int = 0,
) -> None:
    """Save model, optimizer, scheduler and training stats to file.

    Args:
      params:
        It is returned by :func:`get_params`.
      model:
        The training model.
      model_avg:
        The stored model averaged from the start of training.
      optimizer:
        The optimizer used in the training.
      sampler:
       The sampler for the training dataset.
      scaler:
        The scaler used for mix precision training.
    """
    if rank != 0:
        return
    filename = params.exp_dir / f"epoch-{params.cur_epoch}.pt"
    save_checkpoint_impl(
        filename=filename,
        model=model,
        model_avg=model_avg,
        params=params,
        optimizer=optimizer,
        scheduler=scheduler,
        sampler=sampler,
        scaler=scaler,
        rank=rank,
    )

    if params.best_train_epoch == params.cur_epoch:
        best_train_filename = params.exp_dir / "best-train-loss.pt"
        copyfile(src=filename, dst=best_train_filename)

    if params.best_valid_epoch == params.cur_epoch:
        best_valid_filename = params.exp_dir / "best-valid-loss.pt"
        copyfile(src=filename, dst=best_valid_filename)


_V5_NOISE = None


def _v5_pad_feats(params, feature, supervisions):
    """v5.7: append 0.2-1.0 s of quiet-noise fbank frames after the last word of a fraction P of the utterances (the device
    always hears silence after speech, training clips end on the last word; <eou> is learnt with that silence). Frames
    come from NOISE_DIR/*.wav with the training front end (lhotse Fbank, 80 bins); num_frames is updated."""
    global _V5_NOISE
    import glob as _g, random as _r
    p, lo, hi, nd = params.v5_pad_end.split(",")
    if _V5_NOISE is None:
        from lhotse import Fbank, FbankConfig, Recording
        fb = Fbank(FbankConfig(num_mel_bins=feature.shape[-1]))
        _V5_NOISE = [torch.from_numpy(Recording.from_file(f).to_cut().compute_features(fb)) for f in sorted(_g.glob(f"{nd}/*.wav"))]
    lens = supervisions["num_frames"].clone()
    add = []
    for b in range(feature.shape[0]):
        k = int(_r.uniform(float(lo), float(hi)) * 100) if _r.random() < float(p) else 0
        add.append(k)
    m = max(add) if add else 0
    if m == 0:
        return feature
    out = torch.nn.functional.pad(feature, (0, 0, 0, m), value=float(feature.min()))
    for b, k in enumerate(add):
        if k == 0: continue
        n = _V5_NOISE[_r.randrange(len(_V5_NOISE))]
        o = _r.randrange(max(1, n.shape[0] - k))
        L = int(lens[b])
        seg = n[o:o + k].to(out.device, out.dtype)
        out[b, L:L + seg.shape[0]] = seg
        lens[b] = L + seg.shape[0]
    supervisions["num_frames"] = lens
    return out[:, : int(lens.max())]  # the encoder wants the batch exactly as long as its longest utterance


def compute_loss(
    params: AttributeDict,
    model: Union[nn.Module, DDP],
    sp: spm.SentencePieceProcessor,
    batch: dict,
    is_training: bool,
    spec_augment: Optional[SpecAugment] = None,
) -> Tuple[Tensor, MetricsTracker]:
    """
    Compute loss given the model and its inputs.

    Args:
      params:
        Parameters for training. See :func:`get_params`.
      model:
        The model for training. It is an instance of Zipformer in our case.
      batch:
        A batch of data. See `lhotse.dataset.K2SpeechRecognitionDataset()`
        for the content in it.
      is_training:
        True for training. False for validation. When it is True, this
        function enables autograd during computation; when it is False, it
        disables autograd.
      spec_augment:
        The SpecAugment instance used only when use_cr_ctc is True.
    """
    device = model.device if isinstance(model, DDP) else next(model.parameters()).device
    supervisions = batch["supervisions"]
    feature = batch["inputs"]
    assert feature.ndim == 3
    nf_cpu = supervisions["num_frames"]
    max_nf = batch.get("_max_nf")
    if max_nf is None:
        max_nf = int(nf_cpu.max()) if not nf_cpu.is_cuda else int(nf_cpu.max().item())
    if feature.size(1) > max_nf:
        feature = feature[:, :max_nf]
    if not feature.is_cuda:
        feature = feature.to(device, non_blocking=True)
    if is_training and params.v5_pad_end:
        feature = _v5_pad_feats(params, feature, supervisions)
    feature_lens = nf_cpu if nf_cpu.is_cuda else nf_cpu.to(device, non_blocking=True)
    feature_lens = feature_lens.clamp(max=feature.size(1))
    if getattr(params, "lab_cmvn", 0):
        from lab_hooks import apply_cmvn
        feature = apply_cmvn(feature, feature_lens, is_full=(not params.causal))

    batch_idx_train = params.batch_idx_train
    warm_step = params.warm_step

    texts = batch["supervisions"]["text"]
    if params.v5_strip_ellipsis:  # strip Unicode/ASCII ellipsis everywhere & leading stray punct
        import re
        texts = [re.sub(r"^[\s,.;:!?]+", "", re.sub(r"\s+", " ", re.sub(r"(…|\.{2,})", " ", t))).strip() for t in texts]
    if getattr(params, "lab_strip_pnc", 0):
        from lab_hooks import strip_pnc
        texts = strip_pnc(texts)
    from v5tok import LANGS
    langs = [c.supervisions[0].language for c in batch["supervisions"]["cut"]]
    y = k2.RaggedTensor([sp.encode(t, l) for t, l in zip(texts, langs)])
    m_ = model.module if isinstance(model, DDP) else model
    lid = torch.tensor([LANGS.index(l) for l in langs], device=device)
    m_._v5_lang, m_._v5_mask = lid, m_.v5_mask_table[lid]

    use_cr_ctc = params.use_cr_ctc
    use_spec_aug = use_cr_ctc and is_training
    if use_spec_aug:
        supervision_intervals = batch["supervisions"]
        supervision_segments = torch.stack(
            [
                supervision_intervals["sequence_idx"],
                supervision_intervals["start_frame"],
                supervision_intervals["num_frames"],
            ],
            dim=1,
        )  # shape: (S, 3)
    else:
        supervision_segments = None

    with torch.set_grad_enabled(is_training):
        rel_s_ctc = max(0, params.batch_idx_train - params.start_batch)
        m_._ctc_detach = bool(is_training and params.use_ctc and params.start_batch > 0 and rel_s_ctc < 150)
        simple_loss, pruned_loss, ctc_loss, attention_decoder_loss, cr_loss = model(
            x=feature,
            x_lens=feature_lens,
            y=y,
            prune_range=params.prune_range,
            am_scale=params.am_scale,
            lm_scale=params.lm_scale,
            use_cr_ctc=use_cr_ctc,
            use_spec_aug=use_spec_aug,
            spec_augment=spec_augment,
            supervision_segments=supervision_segments,
            time_warp_factor=params.spec_aug_time_warp_factor,
        )

        loss = 0.0

        if params.use_transducer:
            s = params.simple_loss_scale
            # take down the scale on the simple loss from 1.0 at the start
            # to params.simple_loss scale by warm_step.
            simple_loss_scale = (
                s
                if batch_idx_train >= warm_step
                else 1.0 - (batch_idx_train / warm_step) * (1.0 - s)
            )
            pruned_loss_scale = (
                1.0
                if batch_idx_train >= warm_step
                else 0.1 + 0.9 * (batch_idx_train / warm_step)
            )
            loss += simple_loss_scale * simple_loss + pruned_loss_scale * pruned_loss

        if params.use_ctc:
            if is_training and params.start_batch > 0:
                rel_s_ctc = max(0, params.batch_idx_train - params.start_batch)
                ctc_w = 0.05 if rel_s_ctc < 150 else params.ctc_loss_scale * min(1.0, (rel_s_ctc - 149) / 150.0)
            else:
                ctc_w = params.ctc_loss_scale
            loss += ctc_w * ctc_loss
            if use_cr_ctc:
                # linear warmup
                cr_loss_scale = min(batch_idx_train / warm_step, 1.0) * params.cr_loss_scale
                loss += cr_loss_scale * cr_loss

        if params.use_attention_decoder:
            loss += params.attention_decoder_loss_scale * attention_decoder_loss

    distill = None
    k_ev = max(1, getattr(params, "v5_distill_every", 1))
    if is_training and getattr(params, "_teacher", None) and params.batch_idx_train % k_ev == 0:
        # v5.3: encoder-output MSE to the frozen start model; v9: every k_ev steps (weight x k_ev), and the teacher
        # uses the chunk size / left context the student drew for this batch
        keep = torch.tensor([l in params.v5_distill_langs.split(",") for l in langs], device=device)
        if keep.any():
            t = params._teacher[0]
            xi, li = m_._v5_embed_in
            with torch.no_grad():
                t._v5_lang = m_._v5_lang
                t.encoder._force_chunk = getattr(m_.encoder, "_last_chunk", None)
                try:
                    t_out, t_lens = t.forward_encoder(xi, li)
                finally:
                    t.encoder._force_chunk = None
            s_out, s_lens = m_._v5_enc_out
            s_out = s_out.permute(1, 0, 2)
            n = min(s_out.shape[1], t_out.shape[1])
            valid = (torch.arange(n, device=device)[None, :] < s_lens[:, None]) & keep[:, None]
            d = ((s_out[:, :n].float() - t_out[:, :n].float()) ** 2).mean(-1)
            distill = (d * valid).sum()
            loss = loss + params.v5_distill_weight * k_ev * distill

    if is_training and getattr(params, "lab_shared_ffn", 0):
        loss = loss + 0.0 * sum(p.sum() for p in m_.parameters() if p.requires_grad)
    assert loss.requires_grad == is_training

    info = MetricsTracker()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        info["frames"] = (feature_lens // params.subsampling_factor).sum().item()

    # Note: We use reduction=sum while computing the loss.
    info["loss"] = loss.detach().cpu().item()
    if params.use_transducer:
        info["simple_loss"] = simple_loss.detach().cpu().item()
        info["pruned_loss"] = pruned_loss.detach().cpu().item()
    if params.use_ctc:
        info["ctc_loss"] = ctc_loss.detach().cpu().item()
        if params.use_cr_ctc:
            info["cr_loss"] = cr_loss.detach().cpu().item()
    if params.use_attention_decoder:
        info["attn_decoder_loss"] = attention_decoder_loss.detach().cpu().item()
    if distill is not None:
        info["distill"] = distill.detach().cpu().item()

    return loss, info


def compute_validation_loss(
    params: AttributeDict,
    model: Union[nn.Module, DDP],
    sp: spm.SentencePieceProcessor,
    valid_dl: torch.utils.data.DataLoader,
    world_size: int = 1,
) -> MetricsTracker:
    """Run the validation process."""
    model.eval()

    tot_loss = MetricsTracker()

    for batch_idx, batch in enumerate(valid_dl):
        loss, loss_info = compute_loss(
            params=params,
            model=model,
            sp=sp,
            batch=batch,
            is_training=False,
        )
        assert loss.requires_grad is False
        tot_loss = tot_loss + loss_info

    if world_size > 1:
        tot_loss.reduce(loss.device)

    loss_value = tot_loss["loss"] / tot_loss["frames"]
    if loss_value < params.best_valid_loss:
        params.best_valid_epoch = params.cur_epoch
        params.best_valid_loss = loss_value

    return tot_loss



class _CudaBatchPrefetcher:
    """Overlaps pinned RAM -> GPU H2D DMA of the next batch with current GPU compute on a side CUDA stream."""
    def __init__(self, loader, device):
        self.loader = loader
        self.device = device
        self.stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None

    def _preload(self, it):
        try:
            b = next(it)
        except StopIteration:
            return None
        if self.stream is not None and isinstance(b, dict) and "inputs" in b:
            with torch.cuda.stream(self.stream):
                sup = b.get("supervisions", {})
                inp = b["inputs"]
                nf = sup.get("num_frames", None)
                if nf is not None and not nf.is_cuda:
                    m = int(nf.max())
                    if inp.size(1) > m:
                        inp = inp[:, :m]
                    b["_max_nf"] = m
                    sup["num_frames"] = nf.to(self.device, non_blocking=True)
                b["inputs"] = inp.to(self.device, non_blocking=True)
        return b

    def __iter__(self):
        it = iter(self.loader)
        nxt = self._preload(it)
        while nxt is not None:
            cur = nxt
            if self.stream is not None:
                torch.cuda.current_stream(self.device).wait_stream(self.stream)
            nxt = self._preload(it)
            yield cur

def train_one_epoch(
    params: AttributeDict,
    model: Union[nn.Module, DDP],
    optimizer: torch.optim.Optimizer,
    scheduler: LRSchedulerType,
    sp: spm.SentencePieceProcessor,
    train_dl: torch.utils.data.DataLoader,
    valid_dl: torch.utils.data.DataLoader,
    scaler: "GradScaler",
    spec_augment: Optional[SpecAugment] = None,
    model_avg: Optional[nn.Module] = None,
    tb_writer: Optional[SummaryWriter] = None,
    world_size: int = 1,
    rank: int = 0,
) -> None:
    """Train the model for one epoch.

    The training loss from the mean of all frames is saved in
    `params.train_loss`. It runs the validation process every
    `params.valid_interval` batches.

    Args:
      params:
        It is returned by :func:`get_params`.
      model:
        The model for training.
      optimizer:
        The optimizer we are using.
      scheduler:
        The learning rate scheduler, we call step() every step.
      train_dl:
        Dataloader for the training dataset.
      valid_dl:
        Dataloader for the validation dataset.
      scaler:
        The scaler used for mix precision training.
      spec_augment:
        The SpecAugment instance used only when use_cr_ctc is True.
      model_avg:
        The stored model averaged from the start of training.
      tb_writer:
        Writer to write log messages to tensorboard.
      world_size:
        Number of nodes in DDP training. If it is 1, DDP is disabled.
      rank:
        The rank of the node in DDP training. If no DDP is used, it should
        be set to 0.
    """
    model.train()

    tot_loss = MetricsTracker()

    saved_bad_model = False

    def save_bad_model(suffix: str = ""):
        save_checkpoint_impl(
            filename=params.exp_dir / f"bad-model{suffix}-{rank}.pt",
            model=model,
            model_avg=model_avg,
            params=params,
            optimizer=optimizer,
            scheduler=scheduler,
            sampler=train_dl.sampler,
            scaler=scaler,
            rank=0,
        )

    if params.v9_manual_gc:  # v9: no GC at random times per rank (the others wait at the allreduce)
        import gc
        gc.collect(); gc.freeze(); gc.disable()
    _pf_dev = model.device if isinstance(model, DDP) else next(model.parameters()).device
    _ts = int(os.environ.get("V9_TIME_STEPS", "0"))
    _t_prev = time.perf_counter()
    for batch_idx, batch in enumerate(_CudaBatchPrefetcher(train_dl, _pf_dev)):
        _t_data = time.perf_counter()
        if params.v9_manual_gc and batch_idx % params.v9_manual_gc == 0:
            gc.collect(2 if batch_idx % (10 * params.v9_manual_gc) == 0 else 1)  # full pass every 10 N
        if params.v5_max_steps and params.batch_idx_train >= params.v5_max_steps:
            break
        if params.v5_mix and batch_idx % params.v5_steps_per_epoch == 0:
            scheduler.step_epoch(params.batch_idx_train / params.v5_steps_per_epoch)  # virtual epochs
        if batch_idx % 10 == 0:
            set_batch_count(model, get_adjusted_batch_count(params))

        params.batch_idx_train += 1
        batch_size = len(batch["supervisions"]["text"])
        if params.v5_mix:  # v5.1: log the language mix actually drawn (hours per language), every 50 batches
            if batch_idx == 0:
                params._lang_h = {}
            for c in batch["supervisions"]["cut"]:
                lg = c.supervisions[0].language
                params._lang_h[lg] = params._lang_h.get(lg, 0.0) + c.duration / 3600
            if batch_idx % 50 == 0 and rank == 0:
                tot = sum(params._lang_h.values()) or 1.0
                logging.info("lang_mix " + " ".join(f"{k}={100 * v / tot:.1f}%" for k, v in sorted(params._lang_h.items()))
                             + f" over {tot:.1f} h (rank 0, last 50 batches), lr {optimizer.param_groups[0]['lr']:.2e}")
                params._lang_h = {}

        try:
            with torch_autocast(enabled=params.use_autocast, dtype=params.dtype):
                loss, loss_info = compute_loss(
                    params=params,
                    model=model,
                    sp=sp,
                    batch=batch,
                    is_training=True,
                    spec_augment=spec_augment,
                )
            # summary stats
            tot_loss = (tot_loss * (1 - 1 / params.reset_interval)) + loss_info

            # NOTE: We use reduction==sum and loss is computed over utterances
            # in the batch and there is no normalization to it so far.
            if _ts: torch.cuda.synchronize()
            _t_fwd = time.perf_counter()
            scaler.scale(loss).backward()
            if _ts: torch.cuda.synchronize()
            _t_bwd = time.perf_counter()
            scheduler.step_batch(params.batch_idx_train)
            if params.v5_cooldown:  # v5.2: linear cooldown on top of Eden (which resets the LR every batch)
                c0, cn, lr_end = params.v5_cooldown.split(",")
                p = min(1.0, max(0.0, (params.batch_idx_train - int(c0)) / int(cn)))
                for g in optimizer.param_groups:
                    g["lr"] = g["lr"] * params.v5_lr_scale * (1 - p) + float(lr_end) * p

            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            if _ts:
                torch.cuda.synchronize()
                _t_opt = time.perf_counter()
                logging.info(f"[TIME r={rank} s={batch_idx}] data={(_t_data-_t_prev)*1e3:5.1f} fwd={(_t_fwd-_t_data)*1e3:5.1f} bwd={(_t_bwd-_t_fwd)*1e3:5.1f} opt={(_t_opt-_t_bwd)*1e3:5.1f} TOT={(_t_opt-_t_prev)*1e3:6.1f}ms B={batch_size}")
                _t_prev = _t_opt
        except Exception as e:
            logging.info(f"Caught exception: {e}.")
            save_bad_model()
            display_and_save_batch(batch, params=params, sp=sp)
            raise

        if params.print_diagnostics and batch_idx == 5:
            return

        if (
            rank == 0
            and params.batch_idx_train > 0
            and params.batch_idx_train % params.average_period == 0
        ):
            update_averaged_model(
                params=params,
                model_cur=model,
                model_avg=model_avg,
            )

        if (
            params.batch_idx_train > 0
            and params.batch_idx_train % params.save_every_n == 0
        ):
            save_checkpoint_with_global_batch_idx(
                out_dir=params.exp_dir,
                global_batch_idx=params.batch_idx_train,
                model=model,
                model_avg=model_avg,
                params=params,
                optimizer=optimizer,
                scheduler=scheduler,
                sampler=train_dl.sampler,
                scaler=scaler,
                rank=rank,
            )
            remove_checkpoints(
                out_dir=params.exp_dir,
                topk=params.keep_last_k,
                rank=rank,
            )

        if params.use_autocast:
            cur_grad_scale = scaler._scale.item()

            if cur_grad_scale < 0.01:
                if not saved_bad_model:
                    save_bad_model(suffix="-first-warning")
                    saved_bad_model = True
                    if not params.inf_check:
                        register_inf_check_hooks(model)
                logging.warning(f"Grad scale is small: {cur_grad_scale}")

            if cur_grad_scale < 1.0e-05:
                save_bad_model()
                raise_grad_scale_is_too_small_error(cur_grad_scale)

            # If the grad scale was less than 1, try increasing it.    The _growth_interval
            # of the grad scaler is configurable, but we can't configure it to have different
            # behavior depending on the current grad scale.
            if (
                batch_idx % 25 == 0
                and cur_grad_scale < 2.0
                or batch_idx % 100 == 0
                and cur_grad_scale < 8.0
                or batch_idx % 400 == 0
                and cur_grad_scale < 32.0
            ):
                scaler.update(cur_grad_scale * 2.0)

        if batch_idx % params.log_interval == 0:
            cur_lr = max(g["lr"] for g in optimizer.param_groups)
            cur_grad_scale = scaler._scale.item() if params.use_autocast else 1.0

            logging.info(
                f"Epoch {params.cur_epoch}, "
                f"batch {batch_idx}, loss[{loss_info}], "
                f"tot_loss[{tot_loss}], batch size: {batch_size}, "
                f"lr: {cur_lr:.2e}, "
                + (f"grad_scale: {scaler._scale.item()}" if params.use_autocast else "")
            )

            if tb_writer is not None:
                tb_writer.add_scalar(
                    "train/learning_rate", cur_lr, params.batch_idx_train
                )

                loss_info.write_summary(
                    tb_writer, "train/current_", params.batch_idx_train
                )
                tot_loss.write_summary(tb_writer, "train/tot_", params.batch_idx_train)
                if params.use_autocast:
                    tb_writer.add_scalar(
                        "train/grad_scale", cur_grad_scale, params.batch_idx_train
                    )

        if batch_idx % params.valid_interval == 0 and not params.print_diagnostics:
            logging.info("Computing validation loss")
            valid_info = compute_validation_loss(
                params=params,
                model=model,
                sp=sp,
                valid_dl=valid_dl,
                world_size=world_size,
            )
            model.train()
            logging.info(f"Epoch {params.cur_epoch}, validation: {valid_info}")
            logging.info(
                f"Maximum memory allocated so far is {torch.cuda.max_memory_allocated()//1000000}MB"
            )
            if tb_writer is not None:
                valid_info.write_summary(
                    tb_writer, "train/valid_", params.batch_idx_train
                )

    loss_value = tot_loss["loss"] / tot_loss["frames"]
    params.train_loss = loss_value
    if params.train_loss < params.best_train_loss:
        params.best_train_epoch = params.cur_epoch
        params.best_train_loss = params.train_loss


def run(rank, world_size, args):
    torch.backends.cuda.matmul.allow_tf32 = True
    if world_size == 8:
        _numa_cores = {
            0: list(range(0, 32)) + list(range(128, 160)),
            1: list(range(0, 32)) + list(range(128, 160)),
            2: list(range(32, 64)) + list(range(160, 192)),
            3: list(range(32, 64)) + list(range(160, 192)),
            4: list(range(64, 96)) + list(range(192, 224)),
            5: list(range(64, 96)) + list(range(192, 224)),
            6: list(range(96, 128)) + list(range(224, 256)),
            7: list(range(96, 128)) + list(range(224, 256)),
        }
        try:
            os.sched_setaffinity(0, _numa_cores[rank])
        except Exception:
            pass
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass
    """
    Args:
      rank:
        It is a value between 0 and `world_size-1`, which is
        passed automatically by `mp.spawn()` in :func:`main`.
        The node with rank 0 is responsible for saving checkpoint.
      world_size:
        Number of GPUs for DDP training.
      args:
        The return value of get_parser().parse_args()
    """
    params = get_params()
    params.update(vars(args))

    fix_random_seed(params.seed)
    if world_size > 1:
        setup_dist(rank, world_size, params.master_port)

    setup_logger(f"{params.exp_dir}/log/log-train")
    logging.info("Training started")

    if args.tensorboard and rank == 0:
        tb_writer = SummaryWriter(log_dir=f"{params.exp_dir}/tensorboard")
    else:
        tb_writer = None

    device = torch.device("cpu")
    if torch.cuda.is_available():
        device = torch.device("cuda", rank)
    logging.info(f"Device: {device}")

    _sup_dir = os.environ.get("TRAINING_ROOT", str(Path(__file__).resolve().parents[1] / "support"))
    if _sup_dir not in sys.path:
        sys.path.insert(0, _sup_dir)
    from v5tok import Tokenizer, LANGS
    sp = Tokenizer(params.v5_tok_dir)

    # <blk> is defined in local/train_bpe_model.py
    params.blank_id = 0
    params.sos_id = params.eos_id = 1
    params.vocab_size = sp.vocab_size

    if not params.use_transducer:
        if not params.use_attention_decoder:
            params.ctc_loss_scale = 1.0
        else:
            assert params.ctc_loss_scale + params.attention_decoder_loss_scale == 1.0, (
                params.ctc_loss_scale,
                params.attention_decoder_loss_scale,
            )

    if params.use_bf16:  # amp + bf16
        assert torch.cuda.is_bf16_supported(), "Your GPU does not support bf16!"
        assert not params.use_fp16, "You can only use either fp16 or bf16"
        params.dtype = torch.bfloat16
        params.use_autocast = True
    elif params.use_fp16:  # amp + fp16
        params.dtype = torch.float16
        params.use_autocast = True
    else:  # fp32
        params.dtype = torch.float32
        params.use_autocast = False

    logging.info(f"Using dtype={params.dtype}")
    logging.info(f"Use AMP={params.use_autocast}")

    logging.info(params)

    logging.info("About to create model")
    model = get_model(params)
    # v5: language embedding (zero at start: the pretrained encoder is unchanged) and the output masks
    model.use_zapformer = bool(getattr(params, "use_zapformer", 0))
    model.zap_aux_loss_scale = float(getattr(params, "zap_aux_loss_scale", 0.05))
    model.lang_embed = nn.Embedding(16, int(params.encoder_dim.split(",")[0]))
    nn.init.zeros_(model.lang_embed.weight)
    if getattr(params, "lang_dec", 0):
        model.lang_dec = nn.Embedding(16, params.decoder_dim)
        nn.init.zeros_(model.lang_dec.weight)
    if getattr(params, "lang_lr_scale", 1.0) != 1.0:
        model.lang_embed.lr_scale = params.lang_lr_scale
        if getattr(model, "lang_dec", None) is not None:
            model.lang_dec.lr_scale = params.lang_lr_scale
    table = torch.full((len(LANGS), params.vocab_size), -1.0e4)
    for i, l in enumerate(LANGS):
        table[i, :32] = 0.0
        for r in {"en", l}:
            try:
                a, b = sp.range(r)
            except ValueError:
                continue
            table[i, a:b] = 0.0
    # Mask language-exclusive characters from tok_dir/own.json (never mask shared/ASCII!)
    own_path = os.path.join(params.v5_tok_dir, "own.json")
    if os.path.exists(own_path):
        import json as _json
        own_map = _json.load(open(own_path, encoding="utf-8"))
        for i, l in enumerate(LANGS):
            other_chars = set()
            for ol, chars in own_map.items():
                if ol != l:
                    other_chars.update(chars)
            my_chars = set(own_map.get(l, ""))
            forbid = other_chars - my_chars
            if forbid:
                for tid in range(32, params.vocab_size):
                    if any(ch in forbid for ch in sp.pieces[tid]):
                        table[i, tid] = -1.0e4
        logging.info(f"Loaded own.json token mask from {own_path}")
    for gid, l in getattr(sp, "extra_lang", {}).items():
        for i, L in enumerate(LANGS):
            if L != l:
                table[i, gid] = -1.0e4
    model.register_buffer("v5_mask_table", table, persistent=False)
    if params.v5_init:
        src = torch.load(params.v5_init, map_location="cpu", weights_only=True)
        src = src.get("model", src)
        own = model.state_dict()
        keep = {k: v for k, v in src.items() if k in own and own[k].shape == v.shape}
        res = model.load_state_dict(keep, strict=False)
        logging.info(f"v5 init from {params.v5_init}: {len(keep)}/{len(src)} tensors loaded, "
                     f"{len(res.missing_keys)} new: {sorted({k.split('.')[0] for k in res.missing_keys})}")

    num_param = sum([p.numel() for p in model.parameters()])
    logging.info(f"Number of model parameters: {num_param}")

    if params.use_cr_ctc:
        assert params.use_ctc
        assert not params.enable_spec_aug  # we will do spec_augment in model.py
        spec_augment = get_spec_augment(params)
    else:
        spec_augment = None

    assert params.save_every_n >= params.average_period
    model_avg: Optional[nn.Module] = None
    if rank == 0:
        # model_avg is only used with rank 0
        model_avg = copy.deepcopy(model).to(torch.float64)

    assert params.start_epoch > 0, params.start_epoch
    checkpoints = load_checkpoint_if_available(
        params=params, model=model, model_avg=model_avg
    )

    model.to(device)
    if params.v5_distill:  # self-distillation to the frozen starting checkpoint
        teacher = copy.deepcopy(model).eval()
        for p_ in teacher.parameters():
            p_.requires_grad_(False)
        params._teacher = [teacher]  # list: keep it out of params' printing/saving
        # bind the module itself: the name model is rebound to the DDP wrapper below
        model.encoder_embed.register_forward_pre_hook(lambda mod, inp, _m=model: setattr(_m, "_v5_embed_in", (inp[0], inp[1])))
        model.encoder.register_forward_hook(lambda mod, inp, out, _m=model: setattr(_m, "_v5_enc_out", out))
        logging.info(f"v5.3 distillation: teacher = start checkpoint, langs {params.v5_distill_langs}, weight {params.v5_distill_weight}")
    if getattr(params, "lab_ctxjoin", 0):
        from arch_mods import patch_ctx_langdec
        n_cj = patch_ctx_langdec(model)
        model.to(device)
        logging.info(f"lab_ctxjoin enabled: +{n_cj/1e6:.3f}M params")
        if rank == 0:
            model_avg = copy.deepcopy(model).to(torch.float64)
    if getattr(params, "lab_convglu", 0):
        from zipformer3_mods import patch_convglu
        st = patch_convglu(model)
        model.to(device)
        logging.info(f"lab_convglu enabled: {st}")
        if rank == 0: model_avg = copy.deepcopy(model).to(torch.float64)
    if getattr(params, "lab_shared_ffn", 0):
        from zipformer3_mods import patch_shared_ffn
        st = patch_shared_ffn(model, lora_rank=24, stacks=(1, 2, 3, 4, 5))
        model.to(device)
        logging.info(f"lab_shared_ffn enabled: {st}")
        if rank == 0: model_avg = copy.deepcopy(model).to(torch.float64)
    if getattr(params, "use_ctc", False) and params.start_batch > 0 and hasattr(model, "ctc_output"):
        model.ctc_output.lr_scale = 10.0
    if getattr(params, "lab_unet_bridge", 0):
        from arch_mods import patch_unet_bridge
        n_ub = patch_unet_bridge(model)
        model.to(device)
        logging.info(f"lab_unet_bridge enabled: +{n_ub/1e6:.3f}M params")
        if rank == 0:
            model_avg = copy.deepcopy(model).to(torch.float64)
    if getattr(params, "lab_recyc", 0):
        from arch_mods import patch_recyc
        n_rc = patch_recyc(model)
        model.to(device)
        logging.info(f"lab_recyc enabled: +{n_rc/1e6:.3f}M params")
        if rank == 0:
            model_avg = copy.deepcopy(model).to(torch.float64)
    if getattr(params, "lab_vq_scheme", ""):
        from vq_qat import attach_vq_qat
        vq_stats = attach_vq_qat(model, scheme=params.lab_vq_scheme)
        logging.info(f"lab VQ-QAT ({params.lab_vq_scheme}): " + ", ".join(f"{k}={v/1e6:.2f}M" for k, v in vq_stats.items()))
        if rank == 0:
            model_avg = copy.deepcopy(model).to(torch.float64)
    if params.qat_scheme:  # QAT: after the teacher copy (it stays full precision), before DDP and the optimizer
        import torch.nn.utils.parametrize as P
        _sup_dir = os.environ.get("TRAINING_ROOT", str(Path(__file__).resolve().parents[1] / "support"))
        if _sup_dir not in sys.path:
            sys.path.insert(0, _sup_dir)
        from fake_quant import parse as _qparse, part as _qpart, fake_quant as _fq

        if params.v9_compile_fq:  # v9: one fused kernel set per (shape, bits, group) instead of ~12 small launches
            import torch._dynamo as _dynamo  # (a plain "import torch._dynamo" would make torch local to run())
            _dynamo.config.cache_size_limit = max(_dynamo.config.cache_size_limit, 512)
            import torch._inductor.config as _ic
            _ic.emulate_precision_casts = True  # keep the fp16 round trip of the scale, else ~1/3 of weights differ
            _fq_fast = torch.compile(_fq, dynamic=False)
        else:
            _fq_fast = _fq

        class _FQ(nn.Module):  # weight -> its quantize-dequantize value; gradient passes straight through the rounding
            def __init__(self, bits, group):
                super().__init__()
                self.bits, self.group = bits, group

            def forward(self, w):
                return w + (_fq_fast(w.detach(), self.bits, self.group) - w).detach()

        sch = _qparse(params.qat_scheme)
        nq = collections.Counter()
        for mn, mod in list(model.named_modules()):
            w = mod._parameters.get("weight")
            if mn.startswith(("simple_am_proj", "simple_lm_proj", "lang_dec", "lab_")) or "lab_" in mn or w is None or w.dim() < 2:
                continue
            bits, group = sch.get(_qpart(mn + ".weight"), sch.get("rest", sch.get("all", (8, 0))))
            P.register_parametrization(mod, "weight", _FQ(bits, group))
            nq[f"{bits}g{group}"] += w.numel()
        logging.info(f"QAT {params.qat_scheme}: fake-quantized weights {dict((k, f'{v / 1e6:.2f}M') for k, v in nq.items())}")
        if params.v9_compile_fq:  # the compiled fake-quant must give exactly the eager values
            nbad = 0
            for mn, mod in model.named_modules():
                if P.is_parametrized(mod, "weight"):
                    w0 = mod.parametrizations.weight.original.detach().to(device)
                    pq = mod.parametrizations.weight[0]
                    nbad += int(not torch.equal(_fq(w0, pq.bits, pq.group), _fq_fast(w0, pq.bits, pq.group)))
            assert nbad == 0, f"compiled fake-quant differs on {nbad} weights"
            logging.info("v9: compiled fake-quant bit-identical on all quantized weights")
        if rank == 0:  # the running average must have the same (parametrized) parameter names
            model_avg = copy.deepcopy(model).to(torch.float64)
    if os.environ.get("V5_FREEZE_DEC_JOIN", "0") == "1":
        _n_frz = 0
        for _n, _p in model.named_parameters():
            if _n.startswith(("decoder.", "joiner.", "simple_")) or "lang_" in _n:
                _p.requires_grad_(False)
                _n_frz += 1
        logging.info(f"V5_FREEZE_DEC_JOIN=1: froze {_n_frz} decoder/joiner/lang/simple params")
    if getattr(params, "zap_compile_enc", 0) and hasattr(model, "encoder") and hasattr(model.encoder, "encoders"):
        with torch.no_grad():
            _dx = torch.zeros(2, 64, 80, device=device)
            _dl = torch.full((2,), 64, dtype=torch.int64, device=device)
            _xe, _xl = model.encoder_embed(_dx, _dl)
            _xe = _xe.permute(1, 0, 2)
            _ = model.encoder(_xe, _xl)
        _nc = 0
        for _st in model.encoder.encoders:
            for _ly in getattr(_st, "layers", ()):
                _ly.compile(mode="default", dynamic=None)
                _nc += 1
        logging.info(f"zap_compile_enc: compiled {_nc} ZapformerEncoderLayers (mode=default, dynamic=None)")
    if world_size > 1:
        logging.info("Using DDP")
        if params.v9_ddp_static:  # v9: every parameter must take part in every step's loss
            if getattr(params, "tdt_durations", "") and not params.tdt_simple_scale:
                for p_ in list(model.simple_am_proj.parameters()) + list(model.simple_lm_proj.parameters()):
                    p_.requires_grad_(False)  # the simple RNN-T loss is off in this TDT run
            for n_, p_ in model.named_parameters():  # Zipformer2EncoderLayer.bypass_scale (zipformer.py:662): created
                if n_.endswith(".bypass_scale") and ".bypass." not in n_ and ".layers." in n_:  # but never used upstream
                    p_.requires_grad_(False)
            model = DDP(model, device_ids=[rank], find_unused_parameters=False, gradient_as_bucket_view=True)
        else:
            model = DDP(model, device_ids=[rank], find_unused_parameters=True)
            if getattr(params, "lab_shared_ffn", 0):
                for n_, p_ in model.named_parameters():
                    if n_.endswith(".bypass_scale") and ".bypass." not in n_ and ".layers." in n_:
                        p_.requires_grad_(False)
                model._set_static_graph()

    if getattr(params, "lab_muon", 0):
        from lab_hooks import MuonHybridOptimizer
        optimizer = MuonHybridOptimizer(model, base_lr=params.base_lr, muon_lr_ratio=getattr(params, "lab_muon_ratio", 0.45))
        logging.info(f"lab MuonHybridOptimizer enabled: {len(optimizer.muon_group['params'])} 2D matrices on Muon")
    else:
        _pgs = get_parameter_groups_with_lrs(model, lr=params.base_lr, include_names=True)
        if os.environ.get("V5_FREEZE_DEC_JOIN", "0") == "1":
            _pgs = [{"named_params": [(n, p) for n, p in g["named_params"] if p.requires_grad], "lr": g["lr"]} for g in _pgs]
            _pgs = [g for g in _pgs if g["named_params"]]
        optimizer = ScaledAdam(
            _pgs,
            lr=params.base_lr,  # should have no effect
            clipping_scale=2.0,
        )

    scheduler = Eden(optimizer, params.lr_batches, params.lr_epochs, warmup_start=0.1)

    if checkpoints and "optimizer" in checkpoints:
        logging.info("Loading optimizer state dict")
        optimizer.load_state_dict(checkpoints["optimizer"])

    if (
        checkpoints
        and "scheduler" in checkpoints
        and checkpoints["scheduler"] is not None
    ):
        logging.info("Loading scheduler state dict")
        scheduler.load_state_dict(checkpoints["scheduler"])

    if params.print_diagnostics:
        opts = diagnostics.TensorDiagnosticOptions(
            512
        )  # allow 4 megabytes per sub-module
        diagnostic = diagnostics.attach_diagnostics(model, opts)

    if params.inf_check:
        register_inf_check_hooks(model)

    librispeech = LibriSpeechAsrDataModule(args)

    if params.v5_mix:
        import json as _json
        from lhotse import CutSet as _CS
        mix = _json.load(open(params.v5_mix))
        # mux over endlessly repeated sources keeps the weights exactly; infinite_mux drifts toward the largest
        # sources once small ones are exhausted (v5: Ukrainian fell to ~0% of batches around step 22k)
        if params.v9_rank_shard and world_size > 1:  # v9: each rank reads its own 1/world_size of every source
            from v9_data import RankShardManifest
            srcs = [_CS(RankShardManifest(f, rank, world_size)).repeat() for f in mix]
            args.v9_local_sampler = True  # the sampler of each rank then runs as a single-process sampler
        else:
            srcs = [_CS.from_jsonl_lazy(f).repeat() for f in mix]
        train_cuts = _CS.mux(*srcs, weights=list(mix.values()), seed=params.seed)
        # v5.7 end padding happens on the features (compute_loss), see _v5_pad_feats
    elif params.full_libri:
        train_cuts = librispeech.train_all_shuf_cuts()

        # previously we used the following code to load all training cuts,
        # strictly speaking, shuffled training cuts should be used instead,
        # but we leave the code here to demonstrate that there is an option
        # like this to combine multiple cutsets

        # train_cuts = librispeech.train_clean_100_cuts()
        # train_cuts += librispeech.train_clean_360_cuts()
        # train_cuts += librispeech.train_other_500_cuts()
    else:
        train_cuts = librispeech.train_clean_100_cuts()

    def remove_short_and_long_utt(c: Cut):
        # Keep only utterances with duration between 1 second and 20 seconds
        #
        # Caution: There is a reason to select 20.0 here. Please see
        # ../local/display_manifest_statistics.py
        #
        # You should use ../local/display_manifest_statistics.py to get
        # an utterance duration distribution for your dataset to select
        # the threshold
        if c.duration < 1.0 or c.duration > params.v5_max_dur:
            # logging.warning(
            #     f"Exclude cut with ID {c.id} from training. Duration: {c.duration}"
            # )
            return False

        # In pruned RNN-T, we require that T >= S
        # where T is the number of feature frames after subsampling
        # and S is the number of tokens in the utterance

        # In ./zipformer.py, the conv module uses the following expression
        # for subsampling
        T = ((int(c.duration * 100) - 7) // 2 + 1) // 2  # no stored features: frames from duration
        tokens = sp.encode(c.supervisions[0].text, c.supervisions[0].language)
        if 2 in tokens:  # v5: characters outside the language's alphabet
            return False

        # For CTC `(T - 2)  < len(tokens)` is needed. otherwise inf. in loss appears.
        # For Transducer `T < len(tokens)` was okay.
        if (T - 2) < len(tokens):
            logging.warning(
                f"Exclude cut with ID {c.id} from training (too many supervision tokens). "
                f"Number of frames (before subsampling): {c.num_frames}. "
                f"Number of frames (after subsampling): {T}. "
                f"Text: {c.supervisions[0].text}. "
                f"Tokens: {tokens}. "
                f"Number of tokens: {len(tokens)}"
            )
            return False

        if c.recording is not None and c.recording.sources:
            src_p = c.recording.sources[0].source
            if isinstance(src_p, str) and src_p.startswith("/") and not os.path.exists(src_p):
                return False
        return True

    train_cuts = train_cuts.filter(remove_short_and_long_utt)

    if params.start_batch > 0 and checkpoints and "sampler" in checkpoints and not params.v5_mix:  # v5: mix may change
        # We only load the sampler's state dict when it loads a checkpoint
        # saved in the middle of an epoch
        sampler_state_dict = checkpoints["sampler"]
    else:
        sampler_state_dict = None

    train_dl = librispeech.train_dataloaders(
        train_cuts, sampler_state_dict=sampler_state_dict
    )

    if params.v5_valid:
        from lhotse import CutSet as _CS
        valid_cuts = _CS.from_file(params.v5_valid).filter(
            lambda c: not (c.recording and c.recording.sources and isinstance(c.recording.sources[0].source, str) and c.recording.sources[0].source.startswith("/") and not os.path.exists(c.recording.sources[0].source))
        ).to_eager()
    else:
        valid_cuts = librispeech.dev_clean_cuts()
        valid_cuts += librispeech.dev_other_cuts()
    valid_dl = librispeech.valid_dataloaders(valid_cuts)

    if False:  # v5: skipped (infinite sampler)
        scan_pessimistic_batches_for_oom(
            model=model,
            train_dl=train_dl,
            optimizer=optimizer,
            sp=sp,
            params=params,
            spec_augment=spec_augment,
        )

    scaler = create_grad_scaler(enabled=params.use_autocast, init_scale=1.0)
    if checkpoints and "grad_scaler" in checkpoints:
        logging.info("Loading grad scaler state dict")
        scaler.load_state_dict(checkpoints["grad_scaler"])

    for epoch in range(params.start_epoch, params.num_epochs + 1):
        scheduler.step_epoch(epoch - 1)
        fix_random_seed(params.seed + epoch - 1)
        train_dl.sampler.set_epoch(epoch - 1)

        if tb_writer is not None:
            tb_writer.add_scalar("train/epoch", epoch, params.batch_idx_train)

        params.cur_epoch = epoch

        train_one_epoch(
            params=params,
            model=model,
            model_avg=model_avg,
            optimizer=optimizer,
            scheduler=scheduler,
            sp=sp,
            train_dl=train_dl,
            valid_dl=valid_dl,
            scaler=scaler,
            spec_augment=spec_augment,
            tb_writer=tb_writer,
            world_size=world_size,
            rank=rank,
        )

        if params.print_diagnostics:
            diagnostic.print_diagnostics()
            break

        save_checkpoint(
            params=params,
            model=model,
            model_avg=model_avg,
            optimizer=optimizer,
            scheduler=scheduler,
            sampler=train_dl.sampler,
            scaler=scaler,
            rank=rank,
        )

    logging.info("Done!")

    if world_size > 1:
        torch.distributed.barrier()
        cleanup_dist()


def display_and_save_batch(
    batch: dict,
    params: AttributeDict,
    sp: spm.SentencePieceProcessor,
) -> None:
    """Display the batch statistics and save the batch into disk.

    Args:
      batch:
        A batch of data. See `lhotse.dataset.K2SpeechRecognitionDataset()`
        for the content in it.
      params:
        Parameters for training. See :func:`get_params`.
      sp:
        The BPE model.
    """
    from lhotse.utils import uuid4

    filename = f"{params.exp_dir}/batch-{uuid4()}.pt"
    logging.info(f"Saving batch to {filename}")
    torch.save(batch, filename)

    supervisions = batch["supervisions"]
    features = batch["inputs"]

    logging.info(f"features shape: {features.shape}")

    num_tokens = -1
    logging.info(f"num tokens: {num_tokens}")


def scan_pessimistic_batches_for_oom(
    model: Union[nn.Module, DDP],
    train_dl: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    sp: spm.SentencePieceProcessor,
    params: AttributeDict,
    spec_augment: Optional[SpecAugment] = None,
):
    from lhotse.dataset import find_pessimistic_batches

    logging.info(
        "Sanity check -- see if any of the batches in epoch 1 would cause OOM."
    )
    batches, crit_values = find_pessimistic_batches(train_dl.sampler)
    for criterion, cuts in batches.items():
        batch = train_dl.dataset[cuts]
        try:
            with torch_autocast(enabled=params.use_autocast, dtype=params.dtype):
                loss, _ = compute_loss(
                    params=params,
                    model=model,
                    sp=sp,
                    batch=batch,
                    is_training=True,
                    spec_augment=spec_augment,
                )
            loss.backward()
            optimizer.zero_grad()
        except Exception as e:
            if "CUDA out of memory" in str(e):
                logging.error(
                    "Your GPU ran out of memory with the current "
                    "max_duration setting. We recommend decreasing "
                    "max_duration and trying again.\n"
                    f"Failing criterion: {criterion} "
                    f"(={crit_values[criterion]}) ..."
                )
            display_and_save_batch(batch, params=params, sp=sp)
            raise
        logging.info(
            f"Maximum memory allocated so far is {torch.cuda.max_memory_allocated()//1000000}MB"
        )


def main():
    parser = get_parser()
    LibriSpeechAsrDataModule.add_arguments(parser)
    args = parser.parse_args()
    args.exp_dir = Path(args.exp_dir)

    world_size = args.world_size
    assert world_size >= 1
    if world_size > 1:
        mp.spawn(run, args=(world_size, args), nprocs=world_size, join=True)
    else:
        run(rank=0, world_size=1, args=args)


torch.set_num_threads(1)
torch.set_num_interop_threads(1)

if __name__ == "__main__":
    main()
