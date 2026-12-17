from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch

from core.logging_config import get_logger
from core.models.metadata import COHERE_LANGUAGES, LANGUAGE_AUTO

logger = get_logger(__name__)


class CohereASRModel:

    def __init__(self, model, processor, device: str, dtype, batch_size: int) -> None:
        self.model = model
        self.processor = processor
        self.device = device
        self.dtype = dtype
        self.batch_size = max(1, int(batch_size))
        self.pad_token_id = model.generation_config.pad_token_id
        self.max_length = model.generation_config.max_length


def _resolve_language(language: Optional[str]) -> Optional[str]:
    if not language or language == LANGUAGE_AUTO:
        return None
    if language not in COHERE_LANGUAGES:
        logger.warning(f"Cohere Transcribe does not support '{language}'; detecting the language instead")
        return None
    return language


def _pad_rows(rows: list[torch.Tensor], pad_token_id: int) -> torch.Tensor:
    width = max(row.shape[0] for row in rows)
    padded = torch.full((len(rows), width), pad_token_id, dtype=rows[0].dtype)
    for i, row in enumerate(rows):
        padded[i, : row.shape[0]] = row
    return padded


def transcribe_cohere(
    model: CohereASRModel,
    audio: np.ndarray,
    segment_length: int,
    language: Optional[str] = None,
    cancel_check=None,
    progress_callback=None,
) -> Tuple[str, Optional[str]]:
    forced = _resolve_language(language)
    inputs = model.processor.apply_transcription_request(
        np.ascontiguousarray(audio, dtype=np.float32), language=forced
    )
    chunk_index = inputs["audio_chunk_index"]
    total = len(chunk_index)
    rows: list[torch.Tensor] = []
    hit_limit = 0

    for start in range(0, total, model.batch_size):
        if cancel_check and cancel_check():
            break
        if progress_callback:
            progress_callback(start, total)
        batch = slice(start, start + model.batch_size)
        with torch.inference_mode():
            output_ids = model.model.generate(
                input_features=inputs["input_features"][batch].to(model.device, model.dtype),
                attention_mask=inputs["attention_mask"][batch].to(model.device),
                decoder_input_ids=inputs["decoder_input_ids"][batch].to(model.device),
                do_sample=False,
                num_beams=1,
            )
        if model.device == "cuda":
            torch.cuda.empty_cache()
        for row in output_ids.cpu():
            if int((row != model.pad_token_id).sum()) >= model.max_length:
                hit_limit += 1
            rows.append(row)

    if hit_limit:
        logger.warning(
            f"Cohere Transcribe used its whole {model.max_length}-token budget on {hit_limit} chunk(s); "
            "that part of the transcript may repeat itself"
        )
    if not rows:
        return "", forced

    texts = model.processor.decode(
        _pad_rows(rows, model.pad_token_id),
        skip_special_tokens=True,
        audio_chunk_index=chunk_index[: len(rows)],
    )
    return texts[0].strip(), forced
