#!/bin/bash

set -e

ENABLE_SELF_EXPLANATION="${ENABLE_SELF_EXPLANATION:-false}"
ENABLE_COGMAP="${ENABLE_COGMAP:-false}"
ENABLE_ORACLE_COGMAP="${ENABLE_ORACLE_COGMAP:-false}"
ENABLE_PERFORMANCE_METRICS="${ENABLE_PERFORMANCE_METRICS:-false}"
ENABLE_PROFILER="${ENABLE_PROFILER:-false}"
PROFILER_MAX_SAMPLES="${PROFILER_MAX_SAMPLES:-3}"

for flag_name in ENABLE_COGMAP ENABLE_PERFORMANCE_METRICS ENABLE_PROFILER; do
    case "${!flag_name}" in
        true|false) ;;
        *)
            echo "$flag_name must be true or false (got: ${!flag_name})." >&2
            exit 1
            ;;
    esac
done
case "$ENABLE_ORACLE_COGMAP" in
    false|A|B|C) ;;
    *)
        echo "ENABLE_ORACLE_COGMAP must be false, A, B, or C (got: $ENABLE_ORACLE_COGMAP)." >&2
        exit 1
        ;;
esac
if [[ ! "$PROFILER_MAX_SAMPLES" =~ ^[1-9][0-9]*$ ]]; then
    echo "PROFILER_MAX_SAMPLES must be a positive integer (got: $PROFILER_MAX_SAMPLES)." >&2
    exit 1
fi

if [[ "$ENABLE_SELF_EXPLANATION" == "true" ]]; then
    inference_module=lmms_eval.evaluator_self_explanation
else
    inference_module=lmms_eval
fi

if [ -z "$CUDA_VISIBLE_DEVICES" ]; then
    gpu_count=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
else
    IFS=',' read -r -a devices <<< "$CUDA_VISIBLE_DEVICES"
    gpu_count=${#devices[@]}
fi

export OPENAI_API_KEY="" # API KEY FOR OPENAI CHATGPT
export GOOGLE_API_KEY="" # API KEY FOR GOGOLE GEMINI

benchmark=vsibench
output_path=logs/$(TZ="America/New_York" date "+%Y%m%d")
num_processes=4
num_frames=32
sampling_method=""
sampling_cache_dir=""
launcher=accelerate

available_models="llava_one_vision_qwen2_0p5b_ov_32f,llava_one_vision_qwen2_7b_ov_32f,llava_next_video_7b_qwen2_32f,llama3_vila1p5_8b_32f,llama3_longvila_8b_128frames_32f,longva_7b_32f,internvl2_2b_8f,internvl2_8b_8f"

while [[ $# -gt 0 ]]; do
    case "$1" in
    --benchmark)
        benchmark="$2"
        shift 2
        ;;
    --num_processes)
        num_processes="$2"
        shift 2
        ;;
    --num_frames)
        if [[ ! "${2:-}" =~ ^[1-9][0-9]*$ ]]; then
            echo "--num_frames requires a positive integer." >&2
            exit 1
        fi
        num_frames="$2"
        shift 2
        ;;
    --sampling_method)
        case "${2:-}" in
            uniform|motion|spatial|question) sampling_method="$2" ;;
            *)
                echo "--sampling_method requires uniform, motion, spatial, or question." >&2
                exit 1
                ;;
        esac
        shift 2
        ;;
    --sampling_cache_dir)
        if [[ -z "${2:-}" || "$2" == --* || "$2" == *,* ]]; then
            echo "--sampling_cache_dir requires a directory path without commas." >&2
            exit 1
        fi
        sampling_cache_dir="$2"
        shift 2
        ;;
    --model)
        IFS=',' read -r -a models <<<"$2"
        shift 2
        ;;
    --output_path)
        output_path="$2"
        shift 2
        ;;
    --limit)
        limit="$2"
        shift 2
        ;;
    *)
        echo "Unknown argument: $1"
        exit 1
        ;;
    esac
done

if [ "$models" = "all" ]; then
    IFS=',' read -r -a models <<<"$available_models"
fi

# Validate the complete selection before launching any evaluation.
if [[ "$ENABLE_ORACLE_COGMAP" != "false" ]]; then
    if [[ "$ENABLE_COGMAP" == "true" ]]; then
        echo "Set ENABLE_COGMAP=false when ENABLE_ORACLE_COGMAP=$ENABLE_ORACLE_COGMAP." >&2
        exit 1
    fi
    if [[ "$benchmark" != "vsibench" ]]; then
        echo "ENABLE_ORACLE_COGMAP=$ENABLE_ORACLE_COGMAP requires --benchmark vsibench." >&2
        exit 1
    fi
    if [[ ${#models[@]} -eq 0 ]]; then
        echo "ENABLE_ORACLE_COGMAP=$ENABLE_ORACLE_COGMAP requires a LLaVA-OneVision model." >&2
        exit 1
    fi
fi

cogmap_mode=""
if [[ "$ENABLE_COGMAP" == "true" ]]; then
    cogmap_mode="ENABLE_COGMAP=true"
elif [[ "$ENABLE_ORACLE_COGMAP" != "false" ]]; then
    cogmap_mode="ENABLE_ORACLE_COGMAP=$ENABLE_ORACLE_COGMAP"
fi
if [[ -n "$cogmap_mode" ]]; then
    if [[ -n "$sampling_method" && "$sampling_method" != "uniform" ]]; then
        echo "--sampling_method $sampling_method requires baseline inference. Set ENABLE_COGMAP=false and ENABLE_ORACLE_COGMAP=false." >&2
        exit 1
    fi
    for model in "${models[@]}"; do
        case "$model" in
            llava_one_vision_qwen2_0p5b_ov_32f|llava_one_vision_qwen2_7b_ov_32f|llava_one_vision_qwen2_7b_ov_32f_4bit|llava_one_vision_qwen2_72b_ov_32f) ;;
            *)
                echo "$cogmap_mode is supported only for LLaVA-OneVision; unsupported model: $model" >&2
                exit 1
                ;;
        esac
    done
fi

if [[ -n "$sampling_method" || -n "$sampling_cache_dir" ]]; then
    if [[ ${#models[@]} -eq 0 ]]; then
        echo "Frame sampling options require a LLaVA-OneVision --model." >&2
        exit 1
    fi
    for model in "${models[@]}"; do
        case "$model" in
            llava_one_vision_qwen2_0p5b_ov_32f|llava_one_vision_qwen2_7b_ov_32f|llava_one_vision_qwen2_7b_ov_32f_4bit|llava_one_vision_qwen2_72b_ov_32f) ;;
            *)
                echo "Frame sampling options require LLaVA-OneVision; unsupported model: $model" >&2
                exit 1
                ;;
        esac
    done
fi

if [[ "$ENABLE_PERFORMANCE_METRICS" == "true" || "$ENABLE_PROFILER" == "true" ]]; then
    for model in "${models[@]}"; do
        case "$model" in
            llava_one_vision_qwen2_0p5b_ov_32f|llava_one_vision_qwen2_7b_ov_32f|llava_one_vision_qwen2_7b_ov_32f_4bit|llava_one_vision_qwen2_72b_ov_32f) ;;
            *)
                echo "Performance metrics and profiling are supported only for LLaVA-OneVision; unsupported model: $model" >&2
                exit 1
                ;;
        esac
    done
fi

for model in "${models[@]}"; do
    case "$model" in
    "gemini_1p5_flash")
        model_family="gemini_api"
        model_args="model_version=gemini-1.5-flash,modality=video"
        ;;
    "gemini_1p5_pro_002")
        model_family="gemini_api"
        model_args="model_version=gemini-1.5-pro,modality=video"
        ;;
    "gemini_2p0_flash_exp")
        model_family="gemini_api"
        model_args="model_version=gemini-2.0-flash-exp,modality=video"
        ;;
    "gpt_4o_2024_08_06_f16")
        model_family="gpt4v"
        model_args="model_version=gpt-4o-2024-08-06,modality=video,max_frames_num=16"
        ;;
    "llava_one_vision_qwen2_0p5b_ov_32f")
        model_family="llava_onevision"
        model="llava_one_vision_qwen2_0p5b_ov_${num_frames}f"
        model_args="pretrained=lmms-lab/llava-onevision-qwen2-0.5b-ov,conv_template=qwen_1_5,model_name=llava_qwen,max_frames_num=$num_frames"
        ;;
    "llava_one_vision_qwen2_7b_ov_32f")
        model_family="llava_onevision"
        model="llava_one_vision_qwen2_7b_ov_${num_frames}f"
        model_args="pretrained=lmms-lab/llava-onevision-qwen2-7b-ov,conv_template=qwen_1_5,model_name=llava_qwen,max_frames_num=$num_frames"
        ;;
    "llava_one_vision_qwen2_7b_ov_32f_4bit")
        model_family="llava_onevision"
        model="llava_one_vision_qwen2_7b_ov_${num_frames}f_4bit"
        model_args="pretrained=lmms-lab/llava-onevision-qwen2-7b-ov,conv_template=qwen_1_5,model_name=llava_qwen,max_frames_num=$num_frames,load_4bit=true"
        ;;
    "llava_one_vision_qwen2_72b_ov_32f")
        model_family="llava_onevision"
        model_args="pretrained=lmms-lab/llava-onevision-qwen2-72b-ov-sft,conv_template=qwen_1_5,model_name=llava_qwen,max_frames_num=32,device_map=auto"
        num_processes=1
        ;;
    "llava_next_video_7b_qwen2_32f")
        model_family="llava_vid"
        model="llava_next_video_7b_qwen2_${num_frames}f"
        model_args="pretrained=lmms-lab/LLaVA-NeXT-Video-7B-Qwen2,video_decode_backend=decord,conv_template=qwen_1_5,max_frames_num=$num_frames"
        ;;
    "llava_next_video_72b_qwen2_32f")
        model_family="llava_vid"
        model_args="pretrained=lmms-lab/LLaVA-NeXT-Video-72B-Qwen2,video_decode_backend=decord,conv_template=qwen_1_5,max_frames_num=32,device_map=auto"
        num_processes=1
        ;;
    "llama3_vila1p5_8b_32f")
        model_family="vila"
        model="llama3_vila1p5_8b_${num_frames}f"
        model_args="pretrained=Efficient-Large-Model/Llama-3-VILA1.5-8B,attn_implementation=flash_attention_2,video_decode_backend=decord,conv_template=llama_3,max_frames_num=$num_frames"
        ;;
    "llama3_vila1p5_40b_32f")
        model_family="vila"
        model_args="pretrained=Efficient-Large-Model/VILA1.5-40b,attn_implementation=flash_attention_2,video_decode_backend=decord,conv_template=hermes-2,max_frames_num=32,device_map=auto"
        num_processes=1
        ;;
    "llama3_longvila_8b_128frames_32f")
        model_family="vila"
        model="llama3_longvila_8b_128frames_${num_frames}f"
        model_args="pretrained=Efficient-Large-Model/Llama-3-LongVILA-8B-128Frames,attn_implementation=flash_attention_2,video_decode_backend=decord,conv_template=llama_3,device_map=cuda,max_frames_num=$num_frames"
        ;;
    "longva_7b_32f")
        model_family="longva"
        model="longva_7b_${num_frames}f"
        model_args="pretrained=lmms-lab/LongVA-7B,video_decode_backend=decord,conv_template=qwen_1_5,model_name=longva_qwen_7b,max_frames_num=$num_frames"
        ;;
    "internvl2_2b_8f")
        model_family="internvl2"
        model_args="pretrained=OpenGVLab/InternVL2-2B,modality=video,max_frames_num=8"
        ;;
    "internvl2_8b_8f")
        model_family="internvl2"
        model_args="pretrained=OpenGVLab/InternVL2-8B,modality=video,max_frames_num=8"
        ;;
    "internvl2_40b_8f")
        model_family="internvl2"
        model_args="pretrained=OpenGVLab/InternVL2-40B,modality=video,max_frames_num=8,device_map=auto"
        num_processes=1
        ;;
    *)
        echo "Unknown model: $model"
        exit -1
        ;;
    esac

    echo "Start evaluating $model..."

    log_samples_suffix="$model"
    if [[ "$ENABLE_ORACLE_COGMAP" != "false" ]]; then
        model_args="${model_args},oracle_cogmap=${ENABLE_ORACLE_COGMAP}"
        log_samples_suffix="${model}_oracle_cogmap_${ENABLE_ORACLE_COGMAP}"
    elif [[ "$ENABLE_COGMAP" == "true" && "$model_family" == "llava_onevision" ]]; then
        model_args="${model_args},use_cogmap=true"
    fi
    if [[ "$model_family" == "llava_onevision" && ( "$ENABLE_PERFORMANCE_METRICS" == "true" || "$ENABLE_PROFILER" == "true" ) ]]; then
        model_args="${model_args},enable_performance_metrics=${ENABLE_PERFORMANCE_METRICS},enable_profiler=${ENABLE_PROFILER},profiler_max_samples=${PROFILER_MAX_SAMPLES}"
    fi
    if [[ -n "$sampling_method" ]]; then
        model_args="${model_args},sampling_method=${sampling_method}"
        log_samples_suffix="${log_samples_suffix}_${sampling_method}"
    fi
    if [[ -n "$sampling_cache_dir" ]]; then
        model_args="${model_args},sampling_cache_dir=${sampling_cache_dir}"
    fi

    if [ "$launcher" = "python" ]; then
        export LMMS_EVAL_LAUNCHER="python"
        evaluate_script=(python)
    elif [ "$launcher" = "accelerate" ]; then
        export LMMS_EVAL_LAUNCHER="accelerate"
        evaluate_script=(accelerate launch "--num_processes=$num_processes")
    fi

    evaluate_script+=(
        -m "$inference_module"
        --model "$model_family"
        --model_args "$model_args"
        --tasks "$benchmark"
        --batch_size 1
        --log_samples
        --log_samples_suffix "$log_samples_suffix"
        --output_path "$output_path/$benchmark"
    )

    if [ -n "$limit" ]; then
        evaluate_script+=(--limit "$limit")
    fi
    printf '%q ' "${evaluate_script[@]}"
    printf '\n'
    "${evaluate_script[@]}"
done
