<div align="center">

<img width="768" height="512" alt="Cartoon race: IBM Granite crosses the finish line first, NVIDIA Parakeet second and Cohere close behind, Whisper trails, and Qwen ASR reads for top accuracy" src="assets/readme_banner.webp" />

</div>

## Benchmarks (GPU)
* ~2.4 hour audio file here: [`sam_altman_lex_podcast_367.flac`](https://huggingface.co/datasets/reach-vb/random-audios/blob/main/sam_altman_lex_podcast_367.flac)

| Library | Model | VRAM Usage | Real Time | WER |
|---|---|---|---|---|
| [Transformers](https://github.com/huggingface/transformers) | [Granite Speech 5.0 470M TurboCTC](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc) | ~1.4 GB | 1,989x | 3.53% |
| [NeMo](https://github.com/NVIDIA/NeMo) | [Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) | ~2.1 GB | 738x | 3.66% |
| [NeMo](https://github.com/NVIDIA/NeMo) | [Parakeet TDT 0.6B v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) | ~2.2 GB | 702x | 3.34% |
| [Transformers](https://github.com/huggingface/transformers) | [Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) | ~4.8 GB | 669x | 2.41% |
| [Transformers](https://github.com/huggingface/transformers) | [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) | ~8.2 GB | 366x | 2.25% |
| [Transformers](https://github.com/huggingface/transformers) | [Qwen3-ASR 0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf) | ~3.1 GB | 15.6x | 2.73% |
| [Transformers](https://github.com/huggingface/transformers) | [Qwen3-ASR 1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf) | ~5.4 GB | 15.2x | 2.23% |

> All models were run in ```bfloat16``` on an RTX 4090 with Elegant Transcriber's default settings for each model.<br>
> All VRAM measurements include model weights and inference overhead and subtract background usage.<br>
> WER (word error rate) was measured on 15 long English recordings totaling 1 hour 45 minutes; lower is better.

## Benchmarks (CPU)
* Same ~2.4 hour audio file as above.

| Library | Model | RAM Usage | Real Time |
|---|---|---|---|
| [Transformers](https://github.com/huggingface/transformers) | [Granite Speech 5.0 470M TurboCTC](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc) | ~3.3 GB | 22.8x |
| [Transformers](https://github.com/huggingface/transformers) | [Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) | ~9.9 GB | 18.8x |
| [NeMo](https://github.com/NVIDIA/NeMo) | [Parakeet TDT 0.6B v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) | ~6.4 GB | 10.7x |
| [NeMo](https://github.com/NVIDIA/NeMo) | [Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) | ~6.5 GB | 8.8x |
| [Transformers](https://github.com/huggingface/transformers) | [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) | ~16.2 GB | 6.4x |

> All models were run in ```float32``` on an Intel Core i9-13900K using 20 threads, with Elegant Transcriber's default settings for each model.<br>
> RAM is the peak memory of the whole program while transcribing, including the loaded audio.<br>
> The Qwen3-ASR models can run on a CPU, but Elegant Transcriber limits them to the GPU because they are too slow on a CPU to be practical.

## Features
- Batch transcribe multiple files in a directory and optionally all sub-directories.
- Optional timestamps with configurable segment intervals (Parakeet and Granite TurboCTC models)
- Works on GPU (CUDA) and CPU, Windows or Linux (the CPU runs the Parakeet, Granite TurboCTC and Cohere Transcribe models)
- Supported file types: AAC, AMR, ASF, AVI, FLAC, M4A, MKV, MP3, MP4, WAV, WEBM, WMA

## Installation

> GPU mode needs an NVIDIA GeForce GTX 16 / RTX 20 series card or newer, with driver version 580 or newer. Other computers can run it on the CPU.

### 1. Windows (installer)
> Download and run [```Elegant_Transcriber_Setup.exe```](https://github.com/BBC-Esq/Elegant-Transcriber/releases/latest/download/Elegant_Transcriber_Setup.exe) (right-click and run as administrator)

### 2. Windows (from source)

> Download the latest release, unzip and extract, then navigate to the directory containing ```main.py``` and run:

```
python -m venv .
```
```
.\Scripts\activate
```
```
python install.py
```
```
python main.py
```

### 3. Linux (from source)

> Download the latest release, unzip and extract, then navigate to the directory containing ```main.py``` and run:

```
python3 -m venv .
```
```
source bin/activate
```
```
python install.py
```
```
python main.py
```

## Special Thanks
* NVIDIA for the Parakeet models. Parakeet is hands down the best balance of accuracy and compute time for most people IMHO.
* IBM for the Granite Speech models, including Granite Speech 5.0 470M TurboCTC, the fastest model in the program.
* Alibaba's Qwen team for the Qwen3-ASR models, the most accurate in the program, covering 30 languages.
* Cohere for the Cohere Transcribe 2.0 models, which come within a hair of that accuracy at many times the speed, in 14 languages.
* OpenAI for the older Whisper models setting the gold standard for so many years.
