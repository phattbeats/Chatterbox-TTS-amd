# File: engine.py
# Core TTS model loading and speech generation logic.

import gc
import logging
import os
import random
import threading
from collections import OrderedDict
import numpy as np
import torch
import platform

# ── AMD Windows fork: disable cudnn/MIOpen on gfx103X Windows ─────────────────
# MIOpen convolution kernels crash with HIP error 0xC0000005 on AMD RX 6000
# series (gfx1030/1031/1032) under Windows ROCm. Disable cudnn when a gfx103X
# AMD GPU is detected to prevent sporadic crashes during generation.
# This is a no-op on other platforms or NVIDIA GPUs.
# ────────────────────────────────────────────────────────────────────────────────
if torch.cuda.is_available() and platform.system() == "Windows":
    try:
        props = torch.cuda.get_device_properties(0)
        arch = getattr(props, "gcnArchName", "") or ""
        if arch.startswith("gfx103"):
            torch.backends.cudnn.enabled = False
            logging.getLogger(__name__).info(
                "Disabled cudnn/MIOpen for %s on Windows (stability fix)", arch
            )
    except Exception:
        pass  # Fail open — never crash the server over GPU detection
from typing import Optional, Tuple
from pathlib import Path

from chatterbox.tts import ChatterboxTTS  # Main TTS engine class
from chatterbox.models.s3gen.const import (
    S3GEN_SR,
)  # Default sample rate from the engine

# Defensive Turbo import - Turbo may not be available in older package versions
try:
    from chatterbox.tts_turbo import ChatterboxTurboTTS

    TURBO_AVAILABLE = True
except ImportError:
    ChatterboxTurboTTS = None
    TURBO_AVAILABLE = False

# Defensive Multilingual import
try:
    from chatterbox import ChatterboxMultilingualTTS, SUPPORTED_LANGUAGES

    MULTILINGUAL_AVAILABLE = True
except ImportError:
    ChatterboxMultilingualTTS = None
    SUPPORTED_LANGUAGES = {}
    MULTILINGUAL_AVAILABLE = False

# Import the singleton config_manager
from config import config_manager

logger = logging.getLogger(__name__)

# Log Turbo availability status at module load time
if TURBO_AVAILABLE:
    logger.info("ChatterboxTurboTTS is available in the installed chatterbox package.")
else:
    logger.info("ChatterboxTurboTTS not available in installed chatterbox package.")

# Log Multilingual availability status at module load time
if MULTILINGUAL_AVAILABLE:
    logger.info("ChatterboxMultilingualTTS is available in the installed chatterbox package.")
    logger.info(f"Supported languages: {list(SUPPORTED_LANGUAGES.keys())}")
else:
    logger.info("ChatterboxMultilingualTTS not available in installed chatterbox package.")

# Model selector whitelist - maps config values to model types
MODEL_SELECTOR_MAP = {
    # Original model selectors
    "chatterbox": "original",
    "original": "original",
    "resembleai/chatterbox": "original",
    # Turbo model selectors
    "chatterbox-turbo": "turbo",
    "turbo": "turbo",
    "resembleai/chatterbox-turbo": "turbo",
    # Multilingual model selectors
    "chatterbox-multilingual": "multilingual",
    "multilingual": "multilingual",
}

# Paralinguistic tags supported by Turbo model
TURBO_PARALINGUISTIC_TAGS = [
    "laugh",
    "chuckle",
    "sigh",
    "gasp",
    "cough",
    "clear throat",
    "sniff",
    "groan",
    "shush",
]

# --- Global Module Variables ---
chatterbox_model: Optional[ChatterboxTTS] = None
MODEL_LOADED: bool = False
model_device: Optional[str] = (
    None  # Stores the resolved device string ('cuda' or 'cpu')
)

# Track which model type is loaded
loaded_model_type: Optional[str] = None  # "original" or "turbo"
loaded_model_class_name: Optional[str] = None  # "ChatterboxTTS" or "ChatterboxTurboTTS"


def _env_on(name: str, default: str) -> bool:
    return os.environ.get(name, default).strip().lower() in ("on", "1", "true", "yes")


# TTS_WATERMARK=off skips Resemble's Perth watermark. On by default, as upstream.
WATERMARK: bool = _env_on("TTS_WATERMARK", "on")

# --- Turbo fast path (t3_fast.py says what each does) ---
# Both off by default. Turbo on a GPU only (CUDA or ROCm; a ROCm build reports "cuda").
#   TTS_T3_GRAPH=on  graph-replayed token loop, checked at load, falling back to the stock loop
#   TTS_SLIM=on      drop the ~1.5 GiB of VRAM Turbo's generation never uses
T3_GRAPH: bool = _env_on("TTS_T3_GRAPH", "off")
SLIM: bool = _env_on("TTS_SLIM", "off")
fast_path_status: dict = {"t3_graph": "off", "slim": "off"}

# The model holds per-voice state (model.conds), and later the graph decoder holds
# preallocated buffers, so two generations must never run at once. /tts streaming
# runs synthesis on executor threads while the non-streaming paths run it on the
# event loop; this lock is what keeps them from interleaving.
_synth_lock = threading.RLock()  # load/unload take it too

# --- Voice conditioning cache (from upstream devnen 9d0b139, bounded here) ---
# prepare_conditionals() loads the reference clip, runs the voice encoder and the
# S3 speech tokenizer. Chatterbox redoes that on every generate() call that gets an
# audio_prompt_path, i.e. once per chunk. The cache does it once per voice.
# Key: (path, mtime, exaggeration); a changed file gets a new mtime and misses.
# Turbo ignores exaggeration in its conditionals, so its key uses 0.0.
_CONDS_CACHE_MAX = int(os.environ.get("TTS_VOICE_CACHE_SIZE", "16"))
_conds_cache: "OrderedDict[tuple, object]" = OrderedDict()


def _conds_cache_key(path: str, exaggeration: float) -> tuple:
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        mtime = 0.0
    return (path, mtime, float(exaggeration))


def clear_voice_cache() -> None:
    _conds_cache.clear()


def _configure_watermarker(model) -> None:
    """Fix the per-synthesis memory growth in the Perth watermarker, or skip it.

    generate() applies the watermark outside inference mode, so every call records
    an autograd graph through the watermarker's parameters and RSS grows ~3 MiB per
    synthesis (measured by drewlindsey/Chatterbox-TTS-Server #4). Under
    torch.inference_mode the output is bit-identical and nothing is retained."""
    wm = getattr(model, "watermarker", None)
    if wm is None or not hasattr(wm, "apply_watermark"):
        return
    apply = wm.apply_watermark

    if WATERMARK:

        def apply_watermark(*args, **kwargs):
            with torch.inference_mode():
                return apply(*args, **kwargs)

        logger.info("Watermarker runs under torch.inference_mode.")
    else:

        def apply_watermark(signal, sample_rate=None, **_):
            return signal

        logger.info("TTS_WATERMARK=off: clips are not watermarked.")

    wm.apply_watermark = apply_watermark


def set_seed(seed_value: int):
    """
    Sets the seed for torch, random, and numpy for reproducibility.
    This is called if a non-zero seed is provided for generation.
    """
    torch.manual_seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)  # if using multi-GPU
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed_value)
    random.seed(seed_value)
    np.random.seed(seed_value)
    logger.info(f"Global seed set to: {seed_value}")


def _test_cuda_functionality() -> bool:
    """
    Tests if CUDA is actually functional, not just available.

    Returns:
        bool: True if CUDA works, False otherwise.
    """
    if not torch.cuda.is_available():
        return False

    try:
        test_tensor = torch.tensor([1.0])
        test_tensor = test_tensor.cuda()
        test_tensor = test_tensor.cpu()
        return True
    except Exception as e:
        logger.warning(f"CUDA functionality test failed: {e}")
        return False


def _test_mps_functionality() -> bool:
    """
    Tests if MPS is actually functional, not just available.

    Returns:
        bool: True if MPS works, False otherwise.
    """
    if not torch.backends.mps.is_available():
        return False

    try:
        test_tensor = torch.tensor([1.0])
        test_tensor = test_tensor.to("mps")
        test_tensor = test_tensor.cpu()
        return True
    except Exception as e:
        logger.warning(f"MPS functionality test failed: {e}")
        return False


def _get_model_class(selector: str) -> tuple:
    """
    Determines which model class to use based on the config selector value.

    Args:
        selector: The value from config model.repo_id

    Returns:
        Tuple of (model_class, model_type_string)

    Raises:
        ImportError: If Turbo or Multilingual is selected but not available in the package
    """
    selector_normalized = selector.lower().strip()
    model_type = MODEL_SELECTOR_MAP.get(selector_normalized)

    if model_type == "turbo":
        if not TURBO_AVAILABLE:
            raise ImportError(
                f"Model selector '{selector}' requires ChatterboxTurboTTS, "
                f"but it is not available in the installed chatterbox package. "
                f"Please update the chatterbox-tts package to the latest version, "
                f"or use 'chatterbox' to select the original model."
            )
        logger.info(
            f"Model selector '{selector}' resolved to Turbo model (ChatterboxTurboTTS)"
        )
        return ChatterboxTurboTTS, "turbo"

    if model_type == "multilingual":
        if not MULTILINGUAL_AVAILABLE:
            raise ImportError(
                f"Model selector '{selector}' requires ChatterboxMultilingualTTS, "
                f"but it is not available in the installed chatterbox package. "
                f"Please update the chatterbox-tts package to the latest version, "
                f"or use 'chatterbox' to select the original model."
            )
        logger.info(
            f"Model selector '{selector}' resolved to Multilingual model (ChatterboxMultilingualTTS)"
        )
        return ChatterboxMultilingualTTS, "multilingual"

    if model_type == "original":
        logger.info(
            f"Model selector '{selector}' resolved to Original model (ChatterboxTTS)"
        )
        return ChatterboxTTS, "original"

    # Unknown selector - default to original with warning
    logger.warning(
        f"Unknown model selector '{selector}'. "
        f"Valid values: chatterbox, chatterbox-turbo, chatterbox-multilingual, original, turbo, multilingual, "
        f"ResembleAI/chatterbox, ResembleAI/chatterbox-turbo. "
        f"Defaulting to original ChatterboxTTS model."
    )
    return ChatterboxTTS, "original"


def get_model_info() -> dict:
    """
    Returns information about the currently loaded model.
    Used by the API to expose model details to the UI.

    Returns:
        Dictionary containing model information
    """
    return {
        "loaded": MODEL_LOADED,
        "type": loaded_model_type,  # "original", "turbo", or "multilingual"
        "class_name": loaded_model_class_name,
        "device": model_device,
        "sample_rate": chatterbox_model.sr if chatterbox_model else None,
        "supports_paralinguistic_tags": loaded_model_type == "turbo",
        "available_paralinguistic_tags": (
            TURBO_PARALINGUISTIC_TAGS if loaded_model_type == "turbo" else []
        ),
        "turbo_available_in_package": TURBO_AVAILABLE,
        "multilingual_available_in_package": MULTILINGUAL_AVAILABLE,
        "supports_multilingual": loaded_model_type == "multilingual",
        "supported_languages": (
            SUPPORTED_LANGUAGES if loaded_model_type == "multilingual" else {"en": "English"}
        ),
        "fast_path": dict(fast_path_status),
        "watermark": WATERMARK,
        "voice_cache_entries": len(_conds_cache),
    }


def _apply_turbo_fast_path(model, model_type: str, device: str) -> None:
    """TTS_SLIM and TTS_T3_GRAPH for Turbo on a GPU. A step that fails is logged and skipped,
    so the model still serves through the stock path."""
    fast_path_status["t3_graph"] = "off"
    fast_path_status["slim"] = "off"
    if not (T3_GRAPH or SLIM):
        return
    if model_type != "turbo" or device != "cuda" or not torch.cuda.is_available():
        logger.info("Turbo fast path: not Turbo on a GPU, so TTS_T3_GRAPH and TTS_SLIM are ignored.")
        fast_path_status["t3_graph"] = fast_path_status["slim"] = "ignored (not Turbo on GPU)"
        return
    import t3_fast

    if SLIM:
        try:
            freed = t3_fast.slim(model)
            fast_path_status["slim"] = f"on ({freed / 2**30:.2f} GiB freed)"
            logger.info(f"TTS_SLIM: freed {freed / 2**30:.2f} GiB of VRAM the generation never uses.")
        except Exception as e:
            fast_path_status["slim"] = f"failed: {e}"
            logger.exception("TTS_SLIM failed; continuing without it.")
    if T3_GRAPH:
        try:
            eager, replay = t3_fast.install_graph(model)
            fast_path_status["t3_graph"] = f"on (eager diff {eager:.5f}, replay diff {replay:.5f})"
            logger.info(
                f"TTS_T3_GRAPH: graph token loop installed (worst logit difference: "
                f"eager {eager:.5f}, replayed graph {replay:.5f})."
            )
        except Exception as e:
            fast_path_status["t3_graph"] = f"fell back to stock loop: {e}"
            logger.exception("TTS_T3_GRAPH: the graph loop failed its check; using the stock loop.")
    torch.cuda.empty_cache()
    logger.info(
        f"Turbo VRAM after load: {torch.cuda.memory_allocated() / 2**30:.2f} GiB allocated, "
        f"{torch.cuda.memory_reserved() / 2**30:.2f} GiB reserved."
    )


def load_model() -> bool:
    with _synth_lock:
        return _load_model_locked()


def _load_model_locked() -> bool:
    """
    Loads the TTS model.
    This version directly attempts to load from the Hugging Face repository (or its cache)
    using `from_pretrained`, bypassing the local `paths.model_cache` directory.
    Updates global variables `chatterbox_model`, `MODEL_LOADED`, and `model_device`.

    Returns:
        bool: True if the model was loaded successfully, False otherwise.
    """
    global chatterbox_model, MODEL_LOADED, model_device
    global loaded_model_type, loaded_model_class_name

    if MODEL_LOADED:
        logger.info("TTS model is already loaded.")
        return True

    try:
        # Determine processing device with robust CUDA detection and intelligent fallback
        device_setting = config_manager.get_string("tts_engine.device", "auto")

        if device_setting == "auto":
            if _test_cuda_functionality():
                resolved_device_str = "cuda"
                logger.info("CUDA functionality test passed. Using CUDA.")
            elif _test_mps_functionality():
                resolved_device_str = "mps"
                logger.info("MPS functionality test passed. Using MPS.")
            else:
                resolved_device_str = "cpu"
                logger.info("CUDA and MPS not functional or not available. Using CPU.")

        elif device_setting == "cuda":
            if _test_cuda_functionality():
                resolved_device_str = "cuda"
                logger.info("CUDA requested and functional. Using CUDA.")
            else:
                resolved_device_str = "cpu"
                logger.warning(
                    "CUDA was requested in config but functionality test failed. "
                    "PyTorch may not be compiled with CUDA support. "
                    "Automatically falling back to CPU."
                )

        elif device_setting == "mps":
            if _test_mps_functionality():
                resolved_device_str = "mps"
                logger.info("MPS requested and functional. Using MPS.")
            else:
                resolved_device_str = "cpu"
                logger.warning(
                    "MPS was requested in config but functionality test failed. "
                    "PyTorch may not be compiled with MPS support. "
                    "Automatically falling back to CPU."
                )

        elif device_setting == "cpu":
            resolved_device_str = "cpu"
            logger.info("CPU device explicitly requested in config. Using CPU.")

        else:
            logger.warning(
                f"Invalid device setting '{device_setting}' in config. "
                f"Defaulting to auto-detection."
            )
            if _test_cuda_functionality():
                resolved_device_str = "cuda"
            elif _test_mps_functionality():
                resolved_device_str = "mps"
            else:
                resolved_device_str = "cpu"
            logger.info(f"Auto-detection resolved to: {resolved_device_str}")

        model_device = resolved_device_str
        logger.info(f"Final device selection: {model_device}")

        # Get the model selector from config
        model_selector = config_manager.get_string("model.repo_id", "chatterbox-turbo")

        logger.info(f"Model selector from config: '{model_selector}'")

        try:
            # Determine which model class to use
            model_class, model_type = _get_model_class(model_selector)

            logger.info(
                f"Initializing {model_class.__name__} on device '{model_device}'..."
            )
            logger.info(f"Model type: {model_type}")
            if model_type == "turbo":
                logger.info(
                    f"Turbo model supports paralinguistic tags: {TURBO_PARALINGUISTIC_TAGS}"
                )

            # Load the model using from_pretrained - handles HuggingFace downloads automatically
            chatterbox_model = model_class.from_pretrained(device=model_device)

            _apply_turbo_fast_path(chatterbox_model, model_type, model_device)

            # Store model metadata
            loaded_model_type = model_type
            loaded_model_class_name = model_class.__name__

            logger.info(f"Successfully loaded {model_class.__name__} on {model_device}")
            logger.info(f"Model sample rate: {chatterbox_model.sr} Hz")
        except ImportError as e_import:
            logger.error(
                f"Failed to load model due to import error: {e_import}",
                exc_info=True,
            )
            chatterbox_model = None
            MODEL_LOADED = False
            return False
        except Exception as e_hf:
            logger.error(
                f"Failed to load model using from_pretrained: {e_hf}",
                exc_info=True,
            )
            chatterbox_model = None
            MODEL_LOADED = False
            return False

        MODEL_LOADED = True
        if chatterbox_model:
            clear_voice_cache()
            _configure_watermarker(chatterbox_model)
            logger.info(
                f"TTS Model loaded successfully on {model_device}. Engine sample rate: {chatterbox_model.sr} Hz."
            )
        else:
            logger.error(
                "Model loading sequence completed, but chatterbox_model is None. This indicates an unexpected issue."
            )
            MODEL_LOADED = False
            return False

        return True

    except Exception as e:
        logger.error(
            f"An unexpected error occurred during model loading: {e}", exc_info=True
        )
        chatterbox_model = None
        MODEL_LOADED = False
        return False


def synthesize(
    text: str,
    audio_prompt_path: Optional[str] = None,
    temperature: float = 0.8,
    exaggeration: float = 0.5,
    cfg_weight: float = 0.5,
    seed: int = 0,
    language: str = "en",
) -> Tuple[Optional[torch.Tensor], Optional[int]]:
    """
    Synthesizes audio from text using the loaded TTS model.

    Args:
        text: The text to synthesize.
        audio_prompt_path: Path to an audio file for voice cloning or predefined voice.
        temperature: Controls randomness in generation.
        exaggeration: Controls expressiveness.
        cfg_weight: Classifier-Free Guidance weight.
        seed: Random seed for generation. If 0, default randomness is used.
              If non-zero, a global seed is set for reproducibility.
        language: Language code for multilingual model (e.g., 'en', 'it', 'de').

    Returns:
        A tuple containing the audio waveform (torch.Tensor) and the sample rate (int),
        or (None, None) if synthesis fails.
    """
    global chatterbox_model

    if not MODEL_LOADED or chatterbox_model is None:
        logger.error("TTS model is not loaded. Cannot synthesize audio.")
        return None, None

    with _synth_lock:
        return _synthesize_locked(
            text, audio_prompt_path, temperature, exaggeration, cfg_weight, seed, language
        )


def _synthesize_locked(
    text: str,
    audio_prompt_path: Optional[str],
    temperature: float,
    exaggeration: float,
    cfg_weight: float,
    seed: int,
    language: str,
) -> Tuple[Optional[torch.Tensor], Optional[int]]:
    model = chatterbox_model
    if not MODEL_LOADED or model is None:
        logger.error("TTS model was unloaded before synthesis started.")
        return None, None

    try:
        # Set seed globally if a specific seed value is provided and is non-zero.
        if seed != 0:
            logger.info(f"Applying user-provided seed for generation: {seed}")
            set_seed(seed)
        else:
            logger.info(
                "Using default (potentially random) generation behavior as seed is 0."
            )

        logger.debug(
            f"Synthesizing with params: audio_prompt='{audio_prompt_path}', temp={temperature}, "
            f"exag={exaggeration}, cfg_weight={cfg_weight}, seed_applied_globally_if_nonzero={seed}, "
            f"language={language}"
        )

        # Voice conditioning cache: on a hit, hand the model its stored conds and
        # pass no prompt path, so generate() skips prepare_conditionals().
        effective_prompt = audio_prompt_path
        conds_key = None
        if audio_prompt_path and _CONDS_CACHE_MAX > 0 and hasattr(model, "conds"):
            ex_for_key = 0.0 if loaded_model_type == "turbo" else exaggeration
            conds_key = _conds_cache_key(audio_prompt_path, ex_for_key)
            cached = _conds_cache.get(conds_key)
            if cached is not None:
                _conds_cache.move_to_end(conds_key)
                model.conds = cached
                effective_prompt = None
                logger.debug(f"Voice cache hit: {audio_prompt_path}")

        # Call the core model's generate method
        # Multilingual model requires language_id parameter
        if loaded_model_type == "multilingual":
            wav_tensor = model.generate(
                text=text,
                language_id=language,
                audio_prompt_path=effective_prompt,
                temperature=temperature,
                exaggeration=exaggeration,
                cfg_weight=cfg_weight,
            )
        else:
            wav_tensor = model.generate(
                text=text,
                audio_prompt_path=effective_prompt,
                temperature=temperature,
                exaggeration=exaggeration,
                cfg_weight=cfg_weight,
            )

        # First use of this voice: keep the conditionals prepare_conditionals() built.
        if conds_key is not None and effective_prompt is not None:
            if getattr(model, "conds", None) is not None:
                _conds_cache[conds_key] = model.conds
                while len(_conds_cache) > _CONDS_CACHE_MAX:
                    _conds_cache.popitem(last=False)
                logger.debug(f"Cached voice conditionals for: {audio_prompt_path}")

        # The ChatterboxTTS.generate method already returns a CPU tensor.
        return wav_tensor, model.sr

    except Exception as e:
        logger.error(f"Error during TTS synthesis: {e}", exc_info=True)
        return None, None


def unload_model() -> bool:
    with _synth_lock:
        return _unload_model_locked()


def _unload_model_locked() -> bool:
    """
    Unloads the current model and releases all GPU memory.
    Does NOT reload the model - use reload_model() for that.

    Returns:
        bool: True if the model was unloaded successfully, False otherwise.
    """
    global chatterbox_model, MODEL_LOADED, model_device, loaded_model_type, loaded_model_class_name

    logger.info("Initiating model unload sequence...")

    # 1. Unload existing model
    if chatterbox_model is not None:
        logger.info("Unloading TTS model from memory...")
        del chatterbox_model
        chatterbox_model = None

    # 2. Reset state flags and drop cached voice conditionals (they are model-specific)
    MODEL_LOADED = False
    clear_voice_cache()
    model_device = None
    loaded_model_type = None
    loaded_model_class_name = None

    # 3. Force Python Garbage Collection
    gc.collect()
    logger.info("Python garbage collection completed.")

    # 4. Clear GPU Cache (CUDA)
    if torch.cuda.is_available():
        logger.info("Clearing CUDA cache...")
        torch.cuda.empty_cache()

    # 5. Clear GPU Cache (MPS - Apple Silicon)
    if torch.backends.mps.is_available():
        try:
            torch.mps.empty_cache()
            logger.info("Cleared MPS cache.")
        except AttributeError:
            logger.debug(
                "torch.mps.empty_cache() not available in this PyTorch version."
            )

    logger.info("Model unloaded and GPU memory released.")
    return True


def reload_model() -> bool:
    with _synth_lock:
        return _reload_model_locked()


def _reload_model_locked() -> bool:
    """
    Unloads the current model, clears GPU memory, and reloads the model
    based on the current configuration. Used for hot-swapping models
    without restarting the server process.

    Returns:
        bool: True if the new model loaded successfully, False otherwise.
    """
    global chatterbox_model, MODEL_LOADED, model_device, loaded_model_type, loaded_model_class_name

    logger.info("Initiating model hot-swap/reload sequence...")

    # 1. Unload existing model
    if chatterbox_model is not None:
        logger.info("Unloading existing TTS model from memory...")
        del chatterbox_model
        chatterbox_model = None

    # 2. Reset state flags and drop cached voice conditionals (they are model-specific)
    MODEL_LOADED = False
    clear_voice_cache()
    loaded_model_type = None
    loaded_model_class_name = None

    # 3. Force Python Garbage Collection
    gc.collect()
    logger.info("Python garbage collection completed.")

    # 4. Clear GPU Cache (CUDA)
    if torch.cuda.is_available():
        logger.info("Clearing CUDA cache...")
        torch.cuda.empty_cache()

    # 5. Clear GPU Cache (MPS - Apple Silicon)
    if torch.backends.mps.is_available():
        try:
            torch.mps.empty_cache()
            logger.info("Cleared MPS cache.")
        except AttributeError:
            # Older PyTorch versions may not have mps.empty_cache()
            logger.debug(
                "torch.mps.empty_cache() not available in this PyTorch version."
            )

    # 6. Reload model from the (now updated) configuration
    logger.info("Memory cleared. Reloading model from updated config...")
    return load_model()


# --- End File: engine.py ---
