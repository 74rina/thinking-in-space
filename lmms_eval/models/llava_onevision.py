import copy
import json
import logging
import math
import os
import re
import warnings
from contextlib import contextmanager, nullcontext
from datetime import timedelta
from pathlib import Path
from typing import List, Optional, Tuple, Union
from unittest.mock import patch

import numpy as np
import PIL
import torch
import transformers
from accelerate import Accelerator, DistributedType, InitProcessGroupKwargs
from accelerate.state import AcceleratorState
from decord import VideoReader, cpu
from packaging import version
from tqdm import tqdm
from transformers import AutoConfig

from lmms_eval import utils
from lmms_eval.api.instance import Instance
from lmms_eval.api.model import lmms
from lmms_eval.api.registry import register_model
from lmms_eval.models.model_utils.clip_sampler import DEFAULT_CLIP_BATCH_SIZE, ClipSampler
from lmms_eval.models.model_utils.cogmap import (
    COGMAP_GRID_SIZE,
    COGMAP_PROMPT_VERSION,
    build_cogmap_answer_prompt,
    build_cogmap_prompt,
    extract_categories_of_interest,
    normalize_predicted_cogmap,
)
from lmms_eval.models.model_utils.frame_sampling import (
    CLIP_METHODS,
    DEFAULT_CANDIDATE_FRAMES,
    decode_frames,
    no_timing,
    sample_frames,
    validate_sampling_method,
)
from lmms_eval.models.model_utils.load_video import read_video_pyav
from lmms_eval.models.model_utils.oracle_cogmap import ORACLE_COGMAP_MODES, build_oracle_cogmap
from lmms_eval.models.model_utils.sampling_cache import SamplingCache
from lmms_eval.performance import PerformanceRecorder

# Suppress warnings
warnings.filterwarnings("ignore")

# Configure logging
eval_logger = logging.getLogger("lmms-eval")

# Enable TF32 for CUDA
torch.backends.cuda.matmul.allow_tf32 = True

import sys; sys.path = ["LLaVA-NeXT/"] + sys.path
# Import LLaVA modules
try:
    from llava.constants import (
        DEFAULT_IM_END_TOKEN,
        DEFAULT_IM_START_TOKEN,
        DEFAULT_IMAGE_TOKEN,
        IGNORE_INDEX,
        IMAGE_TOKEN_INDEX,
    )
    from llava.conversation import SeparatorStyle, conv_templates
    from llava.mm_utils import (
        KeywordsStoppingCriteria,
        get_model_name_from_path,
        process_images,
        tokenizer_image_token,
    )
    from llava.model.builder import load_pretrained_model
except ImportError as e:
    eval_logger.debug(f"LLaVA is not installed. Please install LLaVA to use this model.\nError: {e}")


# Determine best attention implementation
if version.parse(torch.__version__) >= version.parse("2.1.2"):
    best_fit_attn_implementation = "sdpa"
else:
    best_fit_attn_implementation = "eager"


@contextmanager
def _load_siglip_from_onevision_checkpoint():
    from llava.model.multimodal_encoder.siglip_encoder import SigLipVisionModel

    original_load = SigLipVisionModel.from_pretrained

    def build_vision_model(cls, model_path, *args, **kwargs):
        if model_path != "google/siglip-so400m-patch14-384" or kwargs.get("device_map") is not None:
            return original_load(model_path, *args, **kwargs)

        # The 7B checkpoint contains the complete trained vision tower. Build
        # its modules under the outer loader's init_empty_weights context and
        # let that loader populate them from the OneVision shards.
        eval_logger.info("Using the SigLIP weights included in the OneVision checkpoint")
        config = cls.config_class.from_pretrained(model_path)
        return cls(config)

    # Keep LLaVA-NeXT's tower setup, including removal of the last layer and
    # pooling head. Scope the override to the load of this specific checkpoint.
    with patch.object(SigLipVisionModel, "from_pretrained", classmethod(build_vision_model)):
        yield


@register_model("llava_onevision")
class Llava_OneVision(lmms):
    """
    Llava Model
    """

    def __init__(
        self,
        pretrained: str = "liuhaotian/llava-v1.5-7b",
        truncation: Optional[bool] = True,
        device: Optional[str] = "cuda:0",
        batch_size: Optional[Union[int, str]] = 1,
        model_name: Optional[str] = None,
        attn_implementation: Optional[str] = best_fit_attn_implementation,
        device_map: Optional[str] = "cuda:0",
        conv_template: Optional[str] = "vicuna_v1",
        use_cache: Optional[bool] = True,
        truncate_context: Optional[bool] = False,  # whether to truncate the context in generation, set it False for LLaVA-1.6
        customized_config: Optional[str] = None,  # ends in json
        max_frames_num: Optional[int] = 32,
        mm_spatial_pool_stride: Optional[int] = 2,
        mm_spatial_pool_mode: Optional[str] = "bilinear",
        token_strategy: Optional[str] = "single",  # could be "single" or "multiple", "multiple" denotes adding multiple <image> tokens for each frame
        video_decode_backend: str = "decord",
        use_cogmap: bool = False,
        cogmap_max_new_tokens: int = 512,  # Implementation budget, not a paper hyperparameter.
        enable_performance_metrics: bool = False,
        enable_profiler: bool = False,
        profiler_max_samples: int = 3,
        load_4bit: bool = False,
        oracle_cogmap: Union[bool, str] = False,
        sampling_method: str = "uniform",
        sampling_candidate_frames: int = DEFAULT_CANDIDATE_FRAMES,
        sampling_clip_device: str = "cpu",
        sampling_clip_batch_size: int = DEFAULT_CLIP_BATCH_SIZE,
        sampling_cache: bool = True,
        sampling_cache_dir: Optional[str] = None,
        **kwargs,
    ) -> None:
        super().__init__()
        # Do not use kwargs for now
        assert kwargs == {}, f"Unexpected kwargs: {kwargs}"
        if not isinstance(load_4bit, bool):
            raise ValueError("load_4bit must be a boolean")
        self.load_4bit = load_4bit
        if not isinstance(use_cogmap, bool):
            raise ValueError("use_cogmap must be a boolean")
        if oracle_cogmap is not False and oracle_cogmap not in ORACLE_COGMAP_MODES:
            raise ValueError("oracle_cogmap must be false, A, B, or C")
        if use_cogmap and oracle_cogmap:
            raise ValueError("use_cogmap and oracle_cogmap are mutually exclusive")
        validate_sampling_method(sampling_method)
        if sampling_method != "uniform" and (use_cogmap or oracle_cogmap or video_decode_backend != "decord"):
            raise ValueError("Motion, spatial and question sampling require baseline inference with video_decode_backend=decord")
        if isinstance(sampling_candidate_frames, bool) or not isinstance(sampling_candidate_frames, int) or sampling_candidate_frames <= 0:
            raise ValueError("sampling_candidate_frames must be a positive integer")
        if sampling_clip_device not in ("cpu", "cuda"):
            raise ValueError("sampling_clip_device must be cpu or cuda")
        if isinstance(sampling_clip_batch_size, bool) or not isinstance(sampling_clip_batch_size, int) or sampling_clip_batch_size <= 0:
            raise ValueError("sampling_clip_batch_size must be a positive integer")
        if not isinstance(sampling_cache, bool):
            raise ValueError("sampling_cache must be a boolean")
        self.sampling_method = sampling_method
        self.sampling_candidate_frames = sampling_candidate_frames
        self.clip_sampler = None
        self.sampling_cache = None
        if isinstance(cogmap_max_new_tokens, bool) or not isinstance(cogmap_max_new_tokens, int) or cogmap_max_new_tokens <= 0:
            raise ValueError("cogmap_max_new_tokens must be a positive integer")
        self.use_cogmap = use_cogmap
        self.oracle_cogmap = oracle_cogmap
        self.cogmap_max_new_tokens = cogmap_max_new_tokens
        self.cogmap_cache = {}
        if not isinstance(enable_performance_metrics, bool) or not isinstance(enable_profiler, bool):
            raise ValueError("enable_performance_metrics and enable_profiler must be booleans")
        if isinstance(profiler_max_samples, bool) or not isinstance(profiler_max_samples, int) or profiler_max_samples <= 0:
            raise ValueError("profiler_max_samples must be a positive integer")
        self.enable_performance_metrics = enable_performance_metrics
        self.enable_profiler = enable_profiler
        self.profiler_max_samples = profiler_max_samples
        self.performance_recorder = None

        accelerator_kwargs = InitProcessGroupKwargs(timeout=timedelta(weeks=52))
        accelerator = Accelerator(kwargs_handlers=[accelerator_kwargs])
        if (enable_performance_metrics or enable_profiler) and accelerator.num_processes != 1:
            raise ValueError("Performance measurement and profiling support only a single process and GPU")
        if load_4bit and accelerator.num_processes > 1 and accelerator.distributed_type != DistributedType.MULTI_GPU:
            raise ValueError("4-bit loading supports single-process inference and one CUDA replica per process")
        if accelerator.num_processes > 1:
            self._device = torch.device(f"cuda:{accelerator.local_process_index}")
            self.device_map = f"cuda:{accelerator.local_process_index}"
        elif accelerator.num_processes == 1 and device_map == "auto":
            self._device = torch.device(device)
            self.device_map = device_map
        else:
            self._device = torch.device(f"cuda:{accelerator.local_process_index}")
            self.device_map = f"cuda:{accelerator.local_process_index}"

        if sampling_method in CLIP_METHODS:
            if sampling_clip_device == "cuda" and self.device.type != "cuda":
                raise ValueError("sampling_clip_device=cuda requires a CUDA LLaVA-OneVision device")
            self.clip_sampler = ClipSampler(self.device if sampling_clip_device == "cuda" else "cpu", sampling_clip_batch_size)
            if sampling_cache:
                default_directory = Path(os.getenv("HF_HOME", "~/.cache/huggingface")) / "lmms_eval_frame_features"
                self.sampling_cache = SamplingCache(sampling_cache_dir or default_directory)

        llava_model_args = {
            "multimodal": True,
        }
        if customized_config is not None:
            llava_model_args["customized_config"] = customized_config
        if attn_implementation is not None:
            llava_model_args["attn_implementation"] = attn_implementation
        if "use_flash_attention_2" in kwargs:
            llava_model_args["use_flash_attention_2"] = kwargs["use_flash_attention_2"]
        if load_4bit:
            if not torch.cuda.is_available():
                raise RuntimeError("LLaVA-OneVision 4-bit loading requires a CUDA GPU")
            if not transformers.utils.is_bitsandbytes_available():
                raise ImportError("Install the 4-bit dependency with `python -m pip install -e '.[llava_4bit]'`")
            # The pinned builder's load_4bit flag also passes the legacy load_in_4bit
            # argument, which the pinned Transformers rejects alongside a config.
            llava_model_args["quantization_config"] = transformers.BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                # The builder casts the vision tower after loading. Keep it and the
                # multimodal projector in FP16, along with the output head.
                llm_int8_skip_modules=["vision_tower", "mm_projector", "lm_head"],
            )
        model_name = model_name if model_name is not None else get_model_name_from_path(pretrained)

        self.pretrained = pretrained
        self.token_strategy = token_strategy
        self.max_frames_num = max_frames_num
        self.mm_spatial_pool_stride = mm_spatial_pool_stride
        self.mm_spatial_pool_mode = mm_spatial_pool_mode
        self.video_decode_backend = video_decode_backend

        overwrite_config = {}
        overwrite_config["mm_spatial_pool_stride"] = self.mm_spatial_pool_stride
        overwrite_config["mm_spatial_pool_mode"] = self.mm_spatial_pool_mode
        cfg_pretrained = AutoConfig.from_pretrained(self.pretrained)

        if cfg_pretrained.architectures[0] == "LlavaLlamaForCausalLM":  # Ugly code, only used in  vicuna that needs ROPE
            if "224" in cfg_pretrained.mm_vision_tower:
                least_token_number = self.max_frames_num * (16 // self.mm_spatial_pool_stride) ** 2 + 1000
            else:
                least_token_number = self.max_frames_num * (24 // self.mm_spatial_pool_stride) ** 2 + 1000

            scaling_factor = math.ceil(least_token_number / 4096)
            if scaling_factor >= 2:
                overwrite_config["rope_scaling"] = {"factor": float(scaling_factor), "type": "linear"}
                overwrite_config["max_sequence_length"] = 4096 * scaling_factor
                overwrite_config["tokenizer_model_max_length"] = 4096 * scaling_factor

        llava_model_args["overwrite_config"] = overwrite_config
        use_embedded_siglip = load_4bit and pretrained == "lmms-lab/llava-onevision-qwen2-7b-ov"
        try:
            with _load_siglip_from_onevision_checkpoint() if use_embedded_siglip else nullcontext():
                loaded_model = load_pretrained_model(pretrained, None, model_name, device_map=self.device_map, **llava_model_args)
        except TypeError:
            if load_4bit:
                raise
            # Older LLaVA loaders can reject the multimodal argument.
            llava_model_args.pop("multimodal", None)
            loaded_model = load_pretrained_model(pretrained, None, model_name, device_map=self.device_map, **llava_model_args)
        except torch.cuda.OutOfMemoryError as exc:
            if load_4bit:
                raise torch.cuda.OutOfMemoryError(f"CUDA out of memory during 4-bit model loading ({pretrained})") from exc
            raise
        self._tokenizer, self._model, self._image_processor, self._max_length = loaded_model
        if load_4bit and self.device_map == "auto":
            self._device = self.model.get_input_embeddings().weight.device

        self._config = self._model.config
        self.model.eval()
        self.truncation = truncation
        self.batch_size_per_gpu = int(batch_size)
        self.conv_template = conv_template
        self.use_cache = use_cache
        self.truncate_context = truncate_context
        assert self.batch_size_per_gpu == 1, "Llava currently does not support batched generation. See https://github.com/haotian-liu/LLaVA/issues/754. HF Llava also has this issue."

        if accelerator.num_processes > 1:
            assert accelerator.distributed_type in [DistributedType.FSDP, DistributedType.MULTI_GPU, DistributedType.DEEPSPEED], "Unsupported distributed type provided. Only DDP and FSDP are supported."
            # If you want to use DistributedType.DEEPSPEED, you have to run accelerate config before using the model
            # Also, you have to select zero stage 0 (equivalent to DDP) in order to make the prepare model works
            # I tried to set different parameters in the kwargs to let default zero 2 stage works, but it didn't work.
            if accelerator.distributed_type == DistributedType.DEEPSPEED:
                kwargs = {
                    "train_micro_batch_size_per_gpu": self.batch_size_per_gpu,
                    "train_batch_size": self.batch_size_per_gpu * accelerator.num_processes,
                }
                AcceleratorState().deepspeed_plugin.deepspeed_config_process(must_match=True, **kwargs)
                eval_logger.info("Detected that you are using DistributedType.DEEPSPEED. Make sure you run `accelerate config` and set zero stage to 0")

            if accelerator.distributed_type == DistributedType.FSDP or accelerator.distributed_type == DistributedType.DEEPSPEED:
                self._model = accelerator.prepare(self.model)
            elif load_4bit:
                self._model = accelerator.prepare_model(self.model, device_placement=False, evaluation_mode=True)
            else:
                self._model = accelerator.prepare_model(self.model, evaluation_mode=True)
            self.accelerator = accelerator
            if self.accelerator.is_local_main_process:
                eval_logger.info(f"Using {accelerator.num_processes} devices with data parallelism")
            self._rank = self.accelerator.local_process_index
            self._world_size = self.accelerator.num_processes

        elif accelerator.num_processes == 1 and device_map == "auto":
            eval_logger.info(f"Using {accelerator.num_processes} devices with tensor parallelism")
            self._rank = 0
            self._world_size = 1

        else:
            eval_logger.info(f"Using single device: {self._device}")
            if not load_4bit:
                self.model.to(self._device)
            self._rank = 0
            self._world_size = 1

        if enable_performance_metrics or enable_profiler:
            sampling_configuration = None
            if video_decode_backend == "decord" and not (use_cogmap or oracle_cogmap):
                sampling_configuration = {
                    "method": sampling_method,
                    "frame_budget": max_frames_num,
                    "candidate_frame_budget": max(max_frames_num or 0, sampling_candidate_frames),
                    "candidate_grid": "uniform with baseline frame indices",
                    "decoder": video_decode_backend,
                    "device": str(self.device),
                    "cuda_device_name": torch.cuda.get_device_name(self.device) if self.device.type == "cuda" and torch.cuda.is_available() else None,
                    "dataset_selection": {
                        "start": os.getenv("DATASET_START", "0"),
                        "end_exclusive": os.getenv("DATASET_END"),
                        "shuffle": bool(os.getenv("LMMS_EVAL_SHUFFLE_DOCS")),
                    },
                    "clip": self.clip_sampler.cache_settings if self.clip_sampler is not None else None,
                    "clip_image_cache_directory": str(self.sampling_cache.directory) if self.sampling_cache is not None else None,
                    "clip_image_cache_max_bytes": self.sampling_cache.max_bytes if self.sampling_cache is not None else None,
                }
            self.performance_recorder = PerformanceRecorder(
                enable_metrics=enable_performance_metrics,
                enable_profiler=enable_profiler,
                max_samples=profiler_max_samples,
                device=self.device,
                sampling_configuration=sampling_configuration,
            )
            self.performance_recorder.validate_model(self.model)

    @property
    def config(self):
        # return the associated transformers.AutoConfig for the given pretrained model.
        return self._config

    @property
    def tokenizer(self):
        return self._tokenizer

    @property
    def model(self):
        # returns the model, unwrapping it if using Accelerate
        if hasattr(self, "accelerator"):
            return self.accelerator.unwrap_model(self._model)
        else:
            return self._model

    @property
    def eot_token_id(self):
        # we use EOT because end of *text* is more accurate for what we're doing than end of *sentence*
        return self.tokenizer.eos_token_id

    @property
    def max_length(self):
        return self._max_length

    def pad_sequence(self, input_ids, batch_first, padding_value):
        if self.tokenizer.padding_side == "left":
            input_ids = [torch.flip(_input_ids, [0]) for _input_ids in input_ids]
        input_ids = torch.nn.utils.rnn.pad_sequence(input_ids, batch_first=batch_first, padding_value=padding_value)
        if self.tokenizer.padding_side == "left":
            input_ids = torch.flip(input_ids, [1])
        return input_ids

    @property
    def batch_size(self):
        return self.batch_size_per_gpu

    @property
    def device(self):
        return self._device

    @property
    def rank(self):
        return self._rank

    @property
    def world_size(self):
        return self._world_size

    def tok_encode(self, string: str, left_truncate_len=None, add_special_tokens=None) -> List[int]:
        """ """
        add_special_tokens = False if add_special_tokens is None else add_special_tokens
        encoding = self.tokenizer.encode(string, add_special_tokens=add_special_tokens)
        # left-truncate the encoded context to be at most `left_truncate_len` tokens long
        if left_truncate_len:
            encoding = encoding[-left_truncate_len:]
        return encoding

    def tok_decode(self, tokens):
        try:
            return self.tokenizer.decode(tokens)
        except:
            return self.tokenizer.decode([tokens])

    def loglikelihood(self, requests: List[Instance]) -> List[Tuple[float, bool]]:
        res = []
        pbar = tqdm(total=len(requests), disable=(self.rank != 0), desc="Model Responding")

        for contexts, doc_to_target, doc_to_visual, doc_id, task, split in [reg.args for reg in requests]:
            doc = self.task_dict[task][split][doc_id]
            visual = doc_to_visual(doc)

            if visual is None or visual == []:
                visual = None
                task_type = "text"
                image_tensor = None
            else:
                if len(visual) > 1 or "image_aspect_ratio" not in self._config.__dict__:
                    self._config.image_aspect_ratio = "pad"
                    eval_logger.info(f"In Multi-Image setting, image aspect ratio: {self._config.image_aspect_ratio}")

                if "task_type" in self.metadata and self.metadata["task_type"] == "video" and "sample_frames" in self.metadata:
                    assert type(visual) == list, "sample_frames must be specified for video task"
                    sample_indices = np.linspace(0, len(visual) - 1, self.metadata["sample_frames"], dtype=int)
                    visual = [visual[i] for i in sample_indices]
                    assert len(visual) == self.metadata["sample_frames"]

                    image_tensor = process_images(visual, self._image_processor, self._config)
                    if type(image_tensor) is list:
                        image_tensor = [_image.to(dtype=torch.float16, device=self.device) for _image in image_tensor]
                    else:
                        image_tensor = image_tensor.to(dtype=torch.float16, device=self.device)

                    task_type = "video"

                elif type(visual[0]) == PIL.Image.Image:
                    image_tensor = process_images(visual, self._image_processor, self._config)
                    if type(image_tensor) is list:
                        image_tensor = [_image.to(dtype=torch.float16, device=self.device) for _image in image_tensor]
                    else:
                        image_tensor = image_tensor.to(dtype=torch.float16, device=self.device)

                    task_type = "image"

                elif type(visual[0]) == str:
                    image_tensor = []
                    try:
                        if self.video_decode_backend == "decord":
                            frames = self.load_video(visual, self.max_frames_num, question=doc.get("question") if self.sampling_method == "question" else None)
                        elif self.video_decode_backend == "pyav":
                            frames = read_video_pyav(visual[0], num_frm=self.max_frames_num)
                        image_tensor.append(self._preprocess_video_frames(frames))
                    except Exception as e:
                        if self.load_4bit and isinstance(e, torch.cuda.OutOfMemoryError):
                            raise torch.cuda.OutOfMemoryError(f"CUDA out of memory during video preprocessing for {visual[0]!r}") from e
                        if self.sampling_method != "uniform":
                            raise
                        eval_logger.error(f"Error {e} in loading video")
                        image_tensor = None

                    task_type = "video"

            if image_tensor is not None and len(image_tensor) != 0 and DEFAULT_IMAGE_TOKEN not in contexts:
                placeholder_count = len(visual) if isinstance(visual, list) else 1
                if task_type == "video":
                    placeholder_count = len(frames) if self.token_strategy == "multiple" else 1
                image_tokens = [DEFAULT_IMAGE_TOKEN] * placeholder_count
                image_tokens = " ".join(image_tokens)
                prompts_input = image_tokens + "\n" + contexts
            else:
                prompts_input = contexts

            if "llama_3" in self.conv_template:
                conv = copy.deepcopy(conv_templates[self.conv_template])
            else:
                conv = conv_templates[self.conv_template].copy()

            conv.append_message(conv.roles[0], prompts_input)
            conv.append_message(conv.roles[1], None)
            prompt = conv.get_prompt()

            input_ids = tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).to(self.device)

            if type(doc_to_target) == str:
                continuation = doc_to_target
            else:
                continuation = doc_to_target(self.task_dict[task][split][doc_id])

            conv.messages[-1][1] = continuation
            full_prompt = conv.get_prompt()
            full_input_ids = tokenizer_image_token(full_prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).to(self.device)

            labels = full_input_ids.clone()
            labels[0, : input_ids.shape[1]] = -100

            kwargs = {}
            if task_type == "image":
                kwargs["image_sizes"] = [[v.size[0], v.size[1]] for v in visual] if isinstance(visual, list) else [[visual.size[0], visual.size[1]]]
            elif task_type == "video":
                kwargs["modalities"] = ["video"]
                self._config.mm_spatial_pool_stride = self.mm_spatial_pool_stride
                self._config.mm_spatial_pool_mode = self.mm_spatial_pool_mode

            with torch.inference_mode():
                outputs = self.model(input_ids=full_input_ids, labels=labels, images=image_tensor, use_cache=True, **kwargs)

            loss = outputs["loss"]
            logits = outputs["logits"]
            greedy_tokens = logits.argmax(dim=-1)
            cont_toks = full_input_ids[:, input_ids.shape[1] :]
            greedy_tokens = greedy_tokens[:, input_ids.shape[1] : full_input_ids.shape[1]]
            max_equal = (greedy_tokens == cont_toks).all()

            res.append((float(loss.item()), bool(max_equal)))
            pbar.update(1)

        pbar.close()
        return res

    def flatten(self, input):
        new_list = []
        for i in input:
            for j in i:
                new_list.append(j)
        return new_list

    def load_video(self, video_path, max_frames_num, *, question=None, measurement=None):
        path = video_path if isinstance(video_path, (str, os.PathLike)) else video_path[0]
        path = os.fspath(path)
        if self.use_cogmap or self.oracle_cogmap:
            reader = VideoReader(path, ctx=cpu(0))
            indices = np.linspace(0, len(reader) - 1, max_frames_num, dtype=int)
            return decode_frames(reader, indices)

        phase = measurement.timed if measurement is not None else no_timing
        if measurement is not None:
            measurement.start_video()
        with phase("video_decode"):
            reader = VideoReader(path, ctx=cpu(0))
        with phase("sampling"):
            selection = sample_frames(
                reader,
                max_frames_num,
                self.sampling_method,
                candidate_frames=self.sampling_candidate_frames,
                question=question,
                clip_sampler=self.clip_sampler,
                cache=self.sampling_cache,
                video_path=path,
                phase=phase,
            )
        if not len(selection.indices):
            raise ValueError(f"Video has no frames to sample: {path}")
        frames = decode_frames(reader, selection.indices, phase)
        if measurement is not None:
            measurement.record_frame_selection(path, self.sampling_method, selection)
        return frames

    def _preprocess_video_frames(self, frames):
        pixels = self._image_processor.preprocess(frames, return_tensors="pt")["pixel_values"]
        if self.load_4bit:
            return pixels.to(device=self.device, dtype=torch.float16)
        return pixels.half().cuda()

    def _get_cognitive_map(self, doc, visual, image_tensor, placeholder_count, measurement=None):
        """Generate once per video/category set, reusing the sampled video tensor."""
        if image_tensor is None or len(image_tensor) == 0:
            raise RuntimeError("Cognitive Map generation requires decoded video frames")
        if not visual or len(visual) != 1 or not isinstance(visual[0], str):
            raise RuntimeError("Cognitive Map generation requires one VSI-Bench video path")
        with measurement.phase("cogmap_cache_lookup") if measurement else nullcontext():
            categories = extract_categories_of_interest(doc)
            cache_key = (visual[0], tuple(categories), COGMAP_GRID_SIZE, self.max_frames_num, COGMAP_PROMPT_VERSION)
            if cache_key in self.cogmap_cache:
                if measurement:
                    measurement.mark_map_cache_hit()
                return self.cogmap_cache[cache_key]

        question = " ".join([DEFAULT_IMAGE_TOKEN] * placeholder_count) + "\n" + build_cogmap_prompt(categories)
        if "llama_3" in self.conv_template:
            conv = copy.deepcopy(conv_templates[self.conv_template])
        else:
            conv = conv_templates[self.conv_template].copy()
        conv.append_message(conv.roles[0], question)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()
        input_ids_list = [tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")]
        pad_token_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id
        input_ids = self.pad_sequence(input_ids_list, batch_first=True, padding_value=pad_token_id).to(self.device)
        attention_mask = input_ids.ne(pad_token_id).to(self.device)
        stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
        stopping_criteria = KeywordsStoppingCriteria([stop_str], self.tokenizer, input_ids)
        self._config.mm_spatial_pool_stride = self.mm_spatial_pool_stride
        self._config.mm_spatial_pool_mode = self.mm_spatial_pool_mode
        # This independent budget must not inherit VSI-Bench's 16-token answer limit.
        map_kwargs = {
            "max_new_tokens": self.cogmap_max_new_tokens,
            "temperature": 0,
            "do_sample": False,
            "num_beams": 1,
            "top_p": 1.0,
            "modalities": ["video"],
            "stopping_criteria": [stopping_criteria],
        }
        try:
            with torch.inference_mode():
                if measurement:
                    output = measurement.generate(
                        "map", self.model.generate, generation_args=(input_ids,),
                        generation_kwargs=dict(attention_mask=attention_mask, pad_token_id=pad_token_id, images=image_tensor, use_cache=self.use_cache, **map_kwargs),
                    )
                else:
                    output = self.model.generate(input_ids, attention_mask=attention_mask, pad_token_id=pad_token_id, images=image_tensor, use_cache=self.use_cache, **map_kwargs)
            cogmap = self.tokenizer.batch_decode(output, skip_special_tokens=True)[0]
        except Exception as exc:
            if self.load_4bit and isinstance(exc, torch.cuda.OutOfMemoryError):
                raise torch.cuda.OutOfMemoryError(f"CUDA out of memory during Cognitive Map generation for video {visual[0]!r}") from exc
            raise RuntimeError(f"Cognitive Map generation failed for video {visual[0]!r}") from exc
        if not isinstance(cogmap, str) or not cogmap.strip():
            raise RuntimeError(f"Cognitive Map generation returned empty text for video {visual[0]!r}")
        grid_cogmap = normalize_predicted_cogmap(cogmap, categories)
        self.cogmap_cache[cache_key] = grid_cogmap
        return grid_cogmap

    def generate_until(self, requests: List[Instance]) -> List[str]:
        res = []

        def _collate(request):
            # the negative sign on len(toks) sorts descending - this has a few advantages:
            # - time estimates will always be over not underestimates, which is more useful for planning
            # - to know the size of a batch when going through the list, you know the first one is always the batch
            #   padded context length. this is useful to simplify the batching logic and more importantly to make
            #   automatic adaptive batches much much easier to implement
            # - any OOMs will happen right away rather than near the end
            context = request.args[0]
            toks = self.tok_encode(context)
            return -len(toks), context

        # we group requests by their generation_kwargs,
        # so that we don't try to execute e.g. greedy sampling and temp=0.8 sampling
        # in the same batch.
        metadata = requests[0].metadata
        re_ords = utils.Collator(requests, _collate, group_fn=lambda request: request.args[1], grouping=True)
        chunks = re_ords.get_batched(n=self.batch_size, batch_fn=None)
        num_iters = len(requests) // self.batch_size if len(requests) % self.batch_size == 0 else len(requests) // self.batch_size + 1
        pbar = tqdm(total=num_iters, disable=(self.rank != 0), desc="Model Responding")
        for chunk in chunks:
            print(f"[Inference] {pbar.n + 1}/{num_iters} started", flush=True)
            
            batched_contexts, all_gen_kwargs, batched_doc_to_visual, batched_doc_id, batched_task, batched_split = zip(
                *(request.args for request in chunk)
            )
            task = batched_task[0]
            split = batched_split[0]
            doc = self.task_dict[task][split][batched_doc_id[0]]
            use_cogmap = (self.use_cogmap or self.oracle_cogmap) and doc.get("question_type") == "object_rel_distance"
            cogmap = None
            recorder = self.performance_recorder
            sample_scope = recorder.sample(
                task=task, split=split, doc_id=batched_doc_id[0],
                question_type=doc.get("question_type"), cogmap_applied=use_cogmap,
                request_context=batched_contexts[0],
                map_cache_applicable=not self.oracle_cogmap,
            ) if recorder else nullcontext()
            with sample_scope as measurement:
                if use_cogmap and self.oracle_cogmap:
                    with measurement.phase("oracle_cogmap") if measurement else nullcontext():
                        cogmap = build_oracle_cogmap(doc, self.oracle_cogmap)
                with measurement.phase("video_preprocessing") if measurement else nullcontext():
                    batched_visuals = [batched_doc_to_visual[0](self.task_dict[task][split][ids]) for ids in batched_doc_id]  # [B, N]
                assert len(batched_visuals) == 1

                # we assume all gen kwargs in the batch are the same
                # this is safe to assume because the `grouper` object ensures it.
                gen_kwargs = copy.deepcopy(all_gen_kwargs[0])
                if "until" in gen_kwargs:
                    gen_kwargs.pop("until")

                question_input = []

                for visual, context in zip(batched_visuals, batched_contexts):
                    with measurement.phase("video_preprocessing") if measurement else nullcontext():
                        if visual is None or visual == []:  # for text-only tasks.
                            visual = None
                            task_type = "text"
                            placeholder_count = 0
                            image_tensor = None
                        else:
                            if len(visual) > 1 or "image_aspect_ratio" not in self._config.__dict__:  # for multi image case, we treat per image aspect ratio as "pad" by default.
                                self._config.image_aspect_ratio = getattr(gen_kwargs, "image_aspect_ratio", "pad")
                                eval_logger.info(f"In Multi-Image setting, image aspect ratio: {self._config.image_aspect_ratio}")

                            if "task_type" in metadata and metadata["task_type"] == "video" and "sample_frames" in metadata:  # overwrite logic for video task with multiple static image frames
                                assert type(visual) == list, "sample_frames must be specified for video task"
                                sample_indices = np.linspace(0, len(visual) - 1, metadata["sample_frames"], dtype=int)
                                visual = [visual[i] for i in sample_indices]
                                assert len(visual) == metadata["sample_frames"]

                                image_tensor = process_images(visual, self._image_processor, self._config)
                                if type(image_tensor) is list:
                                    image_tensor = [_image.to(dtype=torch.float16, device=self.device) for _image in image_tensor]
                                else:
                                    image_tensor = image_tensor.to(dtype=torch.float16, device=self.device)

                                task_type = "video"
                                placeholder_count = 1

                            elif type(visual[0]) == PIL.Image.Image:  # For image, multi-image tasks
                                image_tensor = process_images(visual, self._image_processor, self._config)
                                if type(image_tensor) is list:
                                    image_tensor = [_image.to(dtype=torch.float16, device=self.device) for _image in image_tensor]
                                else:
                                    image_tensor = image_tensor.to(dtype=torch.float16, device=self.device)

                                task_type = "image"
                                placeholder_count = len(visual) if isinstance(visual, list) else 1

                            elif type(visual[0]) == str:  # For video task
                                image_tensor = []
                                placeholder_count = 0
                                try:
                                    if self.video_decode_backend == "decord":
                                        frames = self.load_video(
                                            visual,
                                            self.max_frames_num,
                                            question=doc.get("question") if self.sampling_method == "question" else None,
                                            measurement=measurement,
                                        )
                                    elif self.video_decode_backend == "pyav":
                                        frames = read_video_pyav(visual[0], num_frm=self.max_frames_num)
                                    image_tensor.append(self._preprocess_video_frames(frames))
                                    placeholder_count = len(frames) if self.token_strategy == "multiple" else 1
                                except Exception as e:
                                    if self.load_4bit and isinstance(e, torch.cuda.OutOfMemoryError):
                                        raise torch.cuda.OutOfMemoryError(f"CUDA out of memory during video preprocessing for {visual[0]!r}") from e
                                    if use_cogmap:
                                        raise RuntimeError("Cognitive Map inference failed to decode the video") from e
                                    if self.sampling_method != "uniform":
                                        raise
                                    eval_logger.error(f"Error {e} in loading video")
                                    image_tensor = None

                                task_type = "video"

                    answer_context = context
                    if use_cogmap:
                        if task_type != "video":
                            raise RuntimeError("Cognitive Map inference requires video input")
                        if not self.oracle_cogmap:
                            cogmap = self._get_cognitive_map(doc, visual, image_tensor, placeholder_count, measurement=measurement)
                        answer_context = build_cogmap_answer_prompt(cogmap, context, oracle_mode=self.oracle_cogmap)

                    if image_tensor is not None and len(image_tensor) != 0 and DEFAULT_IMAGE_TOKEN not in context:
                        """
                        Three senarios:
                        1. No image, and there for, no image token should be added.
                        2. image token is already specified in the context, so we don't need to add it.
                        3. image token is not specified in the context and there is image inputs, so we need to add it. In this case, we add the image token at the beginning of the context and add a new line.
                        4. For video tasks, we could add a <image> token or multiple <image> tokens for each frame in the context. This depends on the training strategy and should balance in test to decide which is better
                        """
                        # if task_type == "image": # indeed in multi-image case, not the video in frames.
                        #     image_tokens = [DEFAULT_IMAGE_TOKEN] * placeholder_count if isinstance(visual, list) else [DEFAULT_IMAGE_TOKEN]
                        # elif task_type == "video":
                        # image_tokens = [DEFAULT_IMAGE_TOKEN] * placeholder_count if self.token_strategy == "multiple" else [DEFAULT_IMAGE_TOKEN]
                        image_tokens = [DEFAULT_IMAGE_TOKEN] * placeholder_count
                        image_tokens = " ".join(image_tokens)
                        question = image_tokens + "\n" + answer_context
                    else:
                        question = answer_context

                    # This is much safer for llama3, as we now have some object type in it
                    if "llama_3" in self.conv_template:
                        conv = copy.deepcopy(conv_templates[self.conv_template])
                    else:
                        conv = conv_templates[self.conv_template].copy()

                    if utils.is_json(question):  # conversational question input
                        question = json.loads(question)
                        for idx, item in enumerate(question):
                            role = conv.roles[idx % 2]
                            message = item["value"]
                            conv.append_message(role, message)

                        assert len(conv.messages) % 2 == 1
                        conv.append_message(conv.roles[1], None)
                        prompt_question = conv.get_prompt()
                        question_input.append(prompt_question)
                    else:  # only simple string for question
                        conv.append_message(conv.roles[0], question)
                        conv.append_message(conv.roles[1], None)
                        prompt_question = conv.get_prompt()
                        question_input.append(prompt_question)

                # preconfigure gen_kwargs with defaults
                if "max_new_tokens" not in gen_kwargs:
                    gen_kwargs["max_new_tokens"] = 1024
                if "temperature" not in gen_kwargs:
                    gen_kwargs["temperature"] = 0
                if "do_sample" not in gen_kwargs:
                    gen_kwargs["do_sample"] = False
                if "top_p" not in gen_kwargs:
                    gen_kwargs["top_p"] = None
                if "num_beams" not in gen_kwargs:
                    gen_kwargs["num_beams"] = 1

                input_ids_list = [tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt") for prompt in question_input]
                pad_token_ids = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id
                input_ids = self.pad_sequence(input_ids_list, batch_first=True, padding_value=pad_token_ids).to(self.device)
                attention_masks = input_ids.ne(pad_token_ids).to(self.device)

                if task_type == "image":
                    gen_kwargs["image_sizes"] = [batched_visuals[0][idx].size for idx in range(len(batched_visuals[0]))]
                elif task_type == "video":
                    stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
                    keywords = [stop_str]
                    stopping_criteria = KeywordsStoppingCriteria(keywords, self.tokenizer, input_ids)
                    gen_kwargs["modalities"] = ["video"]
                    gen_kwargs["stopping_criteria"] = [stopping_criteria]
                    self._config.mm_spatial_pool_stride = self.mm_spatial_pool_stride
                    self._config.mm_spatial_pool_mode = self.mm_spatial_pool_mode

                # These steps are not in LLaVA's original code, but are necessary for generation to work
                # TODO: attention to this major generation step...
                if "image_aspect_ratio" in gen_kwargs.keys():
                    gen_kwargs.pop("image_aspect_ratio")
                try:
                    with torch.inference_mode():
                        if measurement:
                            text_tokens = None
                            if measurement.sampling is not None:
                                prompt_tokens = input_ids_list[0]
                                text_tokens = int(((prompt_tokens != IMAGE_TOKEN_INDEX) & (prompt_tokens != pad_token_ids)).sum())
                            cont = measurement.generate(
                                "answer", self.model.generate, generation_args=(input_ids,),
                                generation_kwargs=dict(attention_mask=attention_masks, pad_token_id=pad_token_ids, images=image_tensor, use_cache=self.use_cache, **gen_kwargs),
                                text_tokens=text_tokens,
                            )
                        else:
                            cont = self.model.generate(input_ids, attention_mask=attention_masks, pad_token_id=pad_token_ids, images=image_tensor, use_cache=self.use_cache, **gen_kwargs)
                        # cont = self.model.generate(qwen_input_ids, pad_token_id=pad_token_ids, images=image_tensor, use_cache=self.use_cache, **gen_kwargs)

                    with measurement.phase("answer_decoding") if measurement else nullcontext():
                        text_outputs = self.tokenizer.batch_decode(cont, skip_special_tokens=True)
                        text_outputs = [response.strip() for response in text_outputs]
                except torch.cuda.OutOfMemoryError as exc:
                    if self.load_4bit:
                        raise torch.cuda.OutOfMemoryError(f"CUDA out of memory during Answer Generation for {task}/{split} document {batched_doc_id[0]}") from exc
                    raise

                if self.load_4bit:
                    del image_tensor

            # print(self.tokenizer.batch_decode(input_ids % self.tokenizer.vocab_size), text_outputs)
            chunk[0].cogmap_text = cogmap
            res.extend(text_outputs)
            self.cache_hook.add_partial("generate_until", (context, gen_kwargs), text_outputs)
            pbar.update(1)
            # reorder this group of results back to original unsorted form
        res = re_ords.get_original(res)

        pbar.close()
        return res
