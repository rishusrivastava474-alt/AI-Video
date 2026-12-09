"""
Prompt-to-video helpers: write a scene-by-scene script and draw one cartoon image per scene.

Script writing uses any OpenAI-compatible chat API (LLM_BASE_URL / LLM_MODEL / LLM_API_KEY).
Without an LLM the user must paste their own narration.

Image drawing:
  - "pollinations": free but slow without a key (one image per ~45 s per IP); with POLLINATIONS_API_KEY no limit
  - "replicate":    paid, uses REPLICATE_API_TOKEN and REPLICATE_IMAGE_MODEL (default Flux Schnell)
  - "auto":         Pollinations first, then Replicate if a token is set
"""
import io
import json
import logging
import re
import time
from pathlib import Path
from urllib.parse import quote

import httpx
from PIL import Image

from app.core import settings

logger = logging.getLogger("space_consultant.ai")

# Each style is the START of the image prompt ("A flat 2D cartoon illustration of ..."). Image models weigh the
# first words most, and they ignore or even invert negations like "not photorealistic", so only positive words are used.
STYLES = {
    "cartoon": "A flat 2D vector cartoon illustration, thick clean outlines, simple shapes, bright flat colors, children's book style, of",
    "pixar3d": "A 3D animated movie still, Pixar style, big expressive eyes, smooth stylized shapes, soft studio lighting, of",
    "anime": "An anime style illustration, clean line art, vibrant flat colors, expressive eyes, of",
    "storybook": "A children's storybook watercolor illustration, soft pastel colors, hand-painted look, of",
    "realistic": "A realistic high quality photograph, natural soft lighting, sharp focus, shallow depth of field, of",
}
STYLE_LABELS = {
    "realistic": "Realistic (photo-like)",
    "cartoon": "2D Cartoon",
    "pixar3d": "3D Animated (Pixar-like)",
    "anime": "Anime",
    "storybook": "Storybook watercolor",
}
LANGUAGES = ("English", "Hindi", "Hinglish")
COMPOSITION = "Waist-up shot, facing the camera, arms relaxed, hands out of frame, simple uncluttered background. No text, no logo."


# --------------------------------------------------------------------------- script

def llm_configured():
    return bool(settings.llm_base_url and settings.llm_model)


def _chat(system, user):
    headers = {"Content-Type": "application/json"}
    if settings.llm_api_key:
        headers["Authorization"] = "Bearer " + settings.llm_api_key
    payload = {
        "model": settings.llm_model,
        "temperature": 0.7,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }
    with httpx.Client(timeout=90) as client:
        response = client.post(settings.llm_base_url.rstrip("/") + "/chat/completions", headers=headers, json=payload)
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]


def parse_json_object(text):
    """LLMs wrap JSON in prose or ``` fences. Pull out the first {...} object."""
    text = re.sub(r"```(?:json)?", "", text or "")
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("The AI did not return JSON.")
    return json.loads(text[start:end + 1])


def split_script(text, parts):
    """Cut a pasted narration into at most `parts` chunks of sentences with similar length."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?\u0964])\s+|\n+", text.strip()) if s.strip()]
    if not sentences:
        return []
    parts = max(1, min(parts, len(sentences)))
    target = sum(len(s) for s in sentences) / parts
    chunks, current, size = [], [], 0
    for index, sentence in enumerate(sentences):
        current.append(sentence)
        size += len(sentence)
        sentences_left = len(sentences) - index - 1
        chunks_left = parts - len(chunks) - 1
        if len(chunks) < parts - 1 and (size >= target or sentences_left <= chunks_left):
            chunks.append(" ".join(current))
            current, size = [], 0
    if current:
        chunks.append(" ".join(current))
    return chunks


def _mostly_ascii(text):
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and sum(1 for c in letters if ord(c) < 128) / len(letters) > 0.9


def _fallback_prompts(topic, chunks):
    """No AI text service: build image prompts from whatever English text the user gave."""
    prompts = []
    for index, chunk in enumerate(chunks):
        pieces = []
        if _mostly_ascii(topic):
            pieces.append(topic.strip())
        if _mostly_ascii(chunk):
            pieces.append(chunk.strip()[:200])
        pieces.append(f"scene {index + 1} of {len(chunks)}")
        prompts.append("a friendly cartoon scene, " + ", ".join(pieces))
    return prompts


def write_story(topic, scene_count, language="English", own_script="", character=""):
    """
    Returns {"title", "character", "scenes": [{"narration", "image_prompt"}, ...]}.
    Raises RuntimeError with a plain message when no script can be produced.
    """
    scene_count = max(1, int(scene_count))
    own_script = (own_script or "").strip()
    chosen_character = (character or "").strip()

    if own_script:
        chunks = split_script(own_script, scene_count)
        if not chunks:
            raise RuntimeError("The script you pasted is empty.")
        character, prompts = chosen_character, None
        if llm_configured():
            try:
                numbered = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(chunks))
                if chosen_character:
                    character_rule = f"The main character is: {chosen_character}\n"
                else:
                    character_rule = (
                        "Also give one English sentence with FIXED details (age, gender, skin tone, hair, "
                        "outfit colours, accessories) of the main recurring character.\n"
                    )
                user_message = (
                    f"Topic: {topic}\nNarration parts:\n{numbered}\n\n"
                    "For each part write one ENGLISH image prompt describing a clear, SIMPLE cartoon scene: one main "
                    "character standing or smiling calmly in a simple setting, waist-up shot, arms relaxed, never holding, touching or "
                    "pointing at objects, no crowds, no close-ups of hands, "
                    "no text in the image. Do not describe the character's face or clothes in the prompts. "
                    + character_rule
                    + 'Format: {"character": "...", "image_prompts": ["...", "..."]} with exactly '
                    + f"{len(chunks)} prompts."
                )
                raw = _chat(
                    "You turn narration into image prompts for a cartoon video. Reply with JSON only.",
                    user_message,
                )
                data = parse_json_object(raw)
                found = [str(p) for p in data.get("image_prompts", [])]
                if len(found) >= len(chunks):
                    prompts = found[:len(chunks)]
                    character = chosen_character or str(data.get("character", ""))
            except Exception as exc:
                logger.warning("LLM image prompts failed, using plain prompts: %s", exc)
        if prompts is None:
            prompts = _fallback_prompts(topic, chunks)
        return {
            "title": topic[:80],
            "character": character,
            "scenes": [{"narration": c, "image_prompt": p} for c, p in zip(chunks, prompts)],
        }

    if not llm_configured():
        raise RuntimeError(
            "Script writing needs an AI text service. Set LLM_BASE_URL, LLM_MODEL (and LLM_API_KEY), "
            "or paste your own narration in the script box."
        )
    language_rule = {
        "Hindi": "Write the narration in Hindi using Devanagari script.",
        "Hinglish": "Write the narration in Hinglish (Hindi in Roman letters).",
    }.get(language, "Write the narration in simple English.")
    last_error = None
    for _ in range(2):
        try:
            raw = _chat(
                "You write short narrated cartoon explainer videos. Reply with JSON only.",
                f"Topic: {topic}\n"
                + (f"The main character is: {chosen_character}\n" if chosen_character else "")
                + f"Write exactly {scene_count} scenes. {language_rule}\n"
                "Each narration: 1 or 2 short spoken sentences, no scene labels, no emojis, no stage directions.\n"
                "Each image_prompt rules (IMPORTANT, image AI draws busy scenes badly): ENGLISH; exactly ONE main character "
                "(at most one more person far in the background); one simple action; a simple setting with few objects; "
                "waist-up shot with the character facing the camera; the character only stands, smiles or gestures calmly with "
                "arms relaxed: NEVER holding, touching, pointing at or leaning on objects (no posters, tablets, phones, patients), "
                "never crowds, never close-ups of hands; do not describe the character's face or clothes again "
                "(they come from the character field); no text inside the image.\n"
                "The 'character' field: ONE English sentence with FIXED details (age, gender, skin tone, hair, outfit colours, "
                "accessories such as a stethoscope) so every picture shows the same person.\n"
                'Format: {"title": "...", "character": "...", "scenes": [{"narration": "...", "image_prompt": "..."}]}',
            )
            data = parse_json_object(raw)
            scenes = [
                {"narration": str(s.get("narration", "")).strip(), "image_prompt": str(s.get("image_prompt", "")).strip()}
                for s in data.get("scenes", []) if isinstance(s, dict)
            ]
            scenes = [s for s in scenes if s["narration"] and s["image_prompt"]]
            if len(scenes) < 2:
                raise ValueError("The AI returned too few scenes.")
            return {
                "title": str(data.get("title") or topic)[:80],
                "character": chosen_character or str(data.get("character", "")),
                "scenes": scenes[:scene_count],
            }
        except Exception as exc:
            last_error = exc
            logger.warning("Script writing attempt failed: %s", exc)
    raise RuntimeError(f"AI could not write the script: {last_error}")


# --------------------------------------------------------------------------- images

def build_image_prompt(scene_prompt, character, style):
    lead = STYLES.get(style, STYLES["cartoon"])
    who = (character.strip().rstrip(".") + " (the same person in every picture)") if character else "a friendly character"
    return f"{lead} {who}. {scene_prompt.strip().rstrip('.')}. {COMPOSITION}"[:950]


def image_size(aspect_ratio, large=False):
    """Free Pollinations only allows about 768x768 pixels in total; keyed/paid providers can do more."""
    if large:
        return {"9:16": (720, 1280), "16:9": (1280, 720), "1:1": (1024, 1024)}.get(aspect_ratio, (720, 1280))
    return {"9:16": (576, 1024), "16:9": (1024, 576), "1:1": (768, 768)}.get(aspect_ratio, (576, 1024))


def _save_image(data, out_path, crop_bottom=0.0):
    with Image.open(io.BytesIO(data)) as img:
        img = img.convert("RGB")
        if min(img.size) < 256:
            raise RuntimeError("The image service returned a tiny image.")
        if crop_bottom:
            # The free Pollinations service stamps its logo in the bottom corner: cut that strip off.
            img = img.crop((0, 0, img.width, int(img.height * (1 - crop_bottom))))
        img.save(out_path, "JPEG", quality=95)


_FREE_GAP_SECONDS = 46          # Pollinations free tier: one image per IP every ~45 s
_last_free_call = 0.0


def _say(progress, text):
    logger.info("[image] %s", text)
    if progress:
        try:
            progress(text)
        except Exception:
            pass


def _retry_after(response, default=50):
    try:
        return max(1, min(int(float(response.headers.get("retry-after", default))), 120))
    except (TypeError, ValueError):
        return default


def _pollinations(prompt, width, height, seed, out_path, progress=None):
    """
    With POLLINATIONS_API_KEY: paid/credit endpoint gen.pollinations.ai (no per-IP limit).
    Without a key: free anonymous endpoint, which allows one image every ~45 seconds per IP
    (and puts a small logo in the corner). Over the limit it answers 402/429 + Retry-After.
    """
    global _last_free_call
    key = (settings.pollinations_api_key or "").strip()
    if key:
        url = f"https://gen.pollinations.ai/image/{quote(prompt)}"
        headers = {"User-Agent": "SpaceConsultantStudio/1.0", "Authorization": f"Bearer {key}"}
        params = {"width": width, "height": height, "seed": seed, "model": "flux", "nologo": "true"}
    else:
        url = f"https://image.pollinations.ai/prompt/{quote(prompt)}"
        headers = {"User-Agent": "SpaceConsultantStudio/1.0"}
        params = {"width": width, "height": height, "seed": seed}

    for attempt in range(3):
        if not key:
            wait = _last_free_call + _FREE_GAP_SECONDS - time.time()
            if wait > 0:
                _say(progress, f"Waiting {int(wait)}s for the free image slot (Pollinations limit)")
                time.sleep(wait)
        with httpx.Client(timeout=150, follow_redirects=True, headers=headers) as client:
            response = client.get(url, params=params)
        limited = response.status_code in (402, 429)
        if not key and not limited:
            _last_free_call = time.time()
        if limited and attempt < 2:
            if key:
                raise RuntimeError("Pollinations says the key has no credit left (402). Add credit at enter.pollinations.ai.")
            _say(progress, "Free image limit reached, waiting to retry")
            time.sleep(_retry_after(response))
            _last_free_call = 0.0      # Retry-After already waited for the next free slot
            continue
        response.raise_for_status()
        if "image" not in response.headers.get("content-type", ""):
            raise RuntimeError("Pollinations did not return an image.")
        _save_image(response.content, out_path, crop_bottom=0.0 if key else 0.08)
        return


def _replicate(prompt, aspect_ratio, seed, out_path):
    if not settings.replicate_api_token:
        raise RuntimeError("REPLICATE_API_TOKEN is not set.")
    model = settings.replicate_image_model.strip("/")
    headers = {
        "Authorization": f"Bearer {settings.replicate_api_token}",
        "Content-Type": "application/json",
        "Prefer": "wait=60",
    }
    ratio = aspect_ratio if aspect_ratio in ("9:16", "16:9", "1:1") else "9:16"
    body = {"input": {"prompt": prompt, "aspect_ratio": ratio, "output_format": "jpg", "num_outputs": 1, "seed": seed}}
    with httpx.Client(timeout=120, follow_redirects=True) as client:
        response = client.post(f"https://api.replicate.com/v1/models/{model}/predictions", headers=headers, json=body)
        response.raise_for_status()
        data = response.json()
        deadline = time.time() + 180
        while data.get("status") not in ("succeeded", "failed", "canceled"):
            if time.time() > deadline:
                raise RuntimeError("Replicate image timed out.")
            time.sleep(2)
            poll = client.get(data["urls"]["get"], headers=headers)
            poll.raise_for_status()
            data = poll.json()
        if data.get("status") != "succeeded":
            raise RuntimeError(data.get("error") or "Replicate image failed.")
        output = data.get("output")
        image_url = output[0] if isinstance(output, list) else output
        download = client.get(image_url)
        download.raise_for_status()
        _save_image(download.content, out_path)


def generate_image(scene_prompt, character, style, aspect_ratio, seed, out_path, progress=None):
    """Draw one scene. Tries the configured provider(s); raises RuntimeError if all fail."""
    prompt = build_image_prompt(scene_prompt, character, style)
    choice = (settings.image_provider or "auto").lower()
    large = bool(settings.pollinations_api_key) or choice == "replicate"
    width, height = image_size(aspect_ratio, large)
    attempts = []
    if choice in ("auto", "pollinations"):
        attempts += [("Pollinations", lambda s=seed + n: _pollinations(prompt, width, height, s, out_path, progress)) for n in (0, 101)]
    if choice == "replicate" or (choice == "auto" and settings.replicate_api_token):
        attempts.append(("Replicate", lambda: _replicate(prompt, aspect_ratio, seed, out_path)))
    errors = []
    for name, run in attempts:
        try:
            run()
            if Path(out_path).exists() and Path(out_path).stat().st_size > 0:
                return
        except Exception as exc:
            Path(out_path).unlink(missing_ok=True)
            errors.append(f"{name}: {exc}")
            logger.warning("Image attempt failed (%s): %s", name, exc)
            time.sleep(1.5)
    message = "Could not draw the image. " + " | ".join(errors[-2:])
    if "402" in message or "429" in message:
        message += " | The free image service is rate limited. Set POLLINATIONS_API_KEY or REPLICATE_API_TOKEN for reliable images."
    raise RuntimeError(message)
