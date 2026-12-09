import json
import logging
import time
import base64
import mimetypes
import httpx
from pathlib import Path
from app.core import settings

logger = logging.getLogger("space_consultant.talking")


class ReplicateProvider:
    def __init__(self, version):
        if not settings.replicate_api_token:
            raise RuntimeError("REPLICATE_API_TOKEN is not configured")
        if not version:
            raise RuntimeError("REPLICATE_IMAGE_VIDEO_VERSION is not configured")
        self.version = version

    def generate(self, image_path, prompt, output_path):
        image_file = Path(image_path)
        mime_type = mimetypes.guess_type(image_file.name)[0] or "image/jpeg"
        image_data = base64.b64encode(image_file.read_bytes()).decode("ascii")
        image_url = f"data:{mime_type};base64,{image_data}"
        headers = {
            "Authorization": f"Bearer {settings.replicate_api_token}",
            "Content-Type": "application/json",
        }
        with httpx.Client(timeout=60) as client:
            response = client.post(
                "https://api.replicate.com/v1/predictions",
                headers=headers,
                json={
                    "version": self.version,
                    "input": {
                        "image": image_url,
                        "prompt": prompt or "Natural cinematic motion",
                    },
                },
            )
            response.raise_for_status()
            poll_url = response.json().get("urls", {}).get("get")
            if not poll_url:
                raise RuntimeError("Provider returned no polling URL")
            deadline = time.time() + 900
            while time.time() < deadline:
                result = client.get(poll_url, headers=headers)
                result.raise_for_status()
                data = result.json()
                if data.get("status") == "succeeded":
                    output = data.get("output")
                    video_url = output[0] if isinstance(output, list) else output
                    if not isinstance(video_url, str):
                        raise RuntimeError("Provider returned an unsupported video output")
                    download = client.get(video_url, timeout=180)
                    download.raise_for_status()
                    Path(output_path).write_bytes(download.content)
                    return output_path
                if data.get("status") in ("failed", "canceled"):
                    raise RuntimeError(data.get("error") or "Provider job failed")
                time.sleep(4)
        raise RuntimeError("Provider generation timed out")


IMAGE_FIELD_NAMES = ("face", "image", "source_image", "input_image", "input_source", "portrait", "reference_image")
AUDIO_FIELD_NAMES = ("audio", "driven_audio", "driving_audio", "audio_file", "input_audio")


class TalkingAvatarProvider:
    """
    Still picture + speech audio -> a video in which the face speaks (lip-sync), using a Replicate model.
    The model is REPLICATE_TALKING_MODEL (default irulkenzei/musetalk). Replicate models name their inputs
    differently (face / image, audio / driven_audio ...), so the names are read from the model's own schema;
    REPLICATE_TALKING_IMAGE_FIELD / _AUDIO_FIELD override them and REPLICATE_TALKING_EXTRA adds extra inputs (JSON).
    """
    API = "https://api.replicate.com/v1"

    def __init__(self):
        if not settings.replicate_api_token:
            raise RuntimeError("Talking avatars need REPLICATE_API_TOKEN (a paid Replicate model does the lip-sync).")
        self.headers = {"Authorization": f"Bearer {settings.replicate_api_token}"}
        self.model = settings.replicate_talking_model.strip().strip("/")
        if not self.model:
            raise RuntimeError("REPLICATE_TALKING_MODEL is not set.")
        self._version = None
        self._fields = None

    # -- model details (version + input names), looked up once
    def _model_info(self, client):
        if self._fields:
            return self._version, self._fields
        response = client.get(f"{self.API}/models/{self.model}", headers=self.headers)
        if response.status_code == 404:
            raise RuntimeError(f"Replicate model '{self.model}' was not found. Check REPLICATE_TALKING_MODEL.")
        response.raise_for_status()
        latest = response.json().get("latest_version") or {}
        props = (((latest.get("openapi_schema") or {}).get("components") or {}).get("schemas") or {}).get("Input", {}).get("properties", {})
        version = (settings.replicate_talking_avatar_version or "").strip() or latest.get("id")
        if not version:
            raise RuntimeError(f"Replicate model '{self.model}' has no version to run.")

        def pick(preferred, names, default):
            if preferred.strip():
                return preferred.strip()
            return next((n for n in names if n in props), default)

        extra = {}
        if settings.replicate_talking_extra.strip():
            extra = json.loads(settings.replicate_talking_extra)
        if "captions" in props:
            extra.setdefault("captions", False)       # some talking-avatar models burn in captions by default
        self._version = version
        self._fields = {
            "image": pick(settings.replicate_talking_image_field, IMAGE_FIELD_NAMES, "image"),
            "audio": pick(settings.replicate_talking_audio_field, AUDIO_FIELD_NAMES, "audio"),
            "extra": extra,
        }
        return self._version, self._fields

    def _file_url(self, client, path):
        """Upload through the Replicate Files API; fall back to an inline data URL."""
        path = Path(path)
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        data = path.read_bytes()
        try:
            response = client.post(f"{self.API}/files", headers=self.headers, files={"content": (path.name, data, mime)})
            response.raise_for_status()
            url = (response.json().get("urls") or {}).get("get")
            if url:
                return url
        except Exception as exc:
            logger.warning("Replicate file upload failed, sending inline instead: %s", exc)
        return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"

    @staticmethod
    def _output_url(output):
        if isinstance(output, str):
            return output
        if isinstance(output, list) and output:
            return TalkingAvatarProvider._output_url(output[0])
        if isinstance(output, dict):
            for key in ("video", "url", "output", "mp4"):
                if output.get(key):
                    return TalkingAvatarProvider._output_url(output[key])
        raise RuntimeError("The talking-avatar model returned no video.")

    def generate(self, image_path, audio_path, output_path, progress=None, timeout=1500):
        with httpx.Client(timeout=120, follow_redirects=True) as client:
            version, fields = self._model_info(client)
            body = {"version": version, "input": {
                fields["image"]: self._file_url(client, image_path),
                fields["audio"]: self._file_url(client, audio_path),
                **fields["extra"],
            }}
            response = client.post(f"{self.API}/predictions", headers={**self.headers, "Content-Type": "application/json"}, json=body)
            response.raise_for_status()
            data = response.json()
            poll_url = (data.get("urls") or {}).get("get")
            if not poll_url:
                raise RuntimeError("Replicate returned no polling URL.")
            deadline = time.time() + timeout
            while data.get("status") not in ("succeeded", "failed", "canceled"):
                if time.time() > deadline:
                    raise RuntimeError("The talking-avatar model timed out.")
                time.sleep(5)
                poll = client.get(poll_url, headers=self.headers)
                poll.raise_for_status()
                data = poll.json()
            if data.get("status") != "succeeded":
                raise RuntimeError(f"The talking-avatar model failed: {data.get('error') or data.get('status')}")
            download = client.get(self._output_url(data.get("output")), timeout=300)
            download.raise_for_status()
            Path(output_path).write_bytes(download.content)
            if Path(output_path).stat().st_size == 0:
                raise RuntimeError("The talking-avatar model returned an empty video.")
            return output_path
