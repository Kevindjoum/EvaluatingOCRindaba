"""Soumission officielle GLM-OCR FP16 pour le Challenge OCR.

Interface conforme a starter_kit/evaluate.py :
- load_model() -> object : charge GlmOcrForConditionalGeneration en FP16 (hors chronometrage).
- predict(model, image) -> str : transcrit une page RGB 200 DPI avec masquage du badge CamScanner
  et nettoyage des repetitions.
"""
from math import sqrt
import os
from pathlib import Path
import sys

from PIL import Image
import torch
from transformers import AutoProcessor, GlmOcrForConditionalGeneration

sys.path.insert(0, str(Path(__file__).resolve().parent))
from filigrane import masquer_filigrane, nettoyer  # noqa: E402

MODEL_ID = "zai-org/GLM-OCR"
MODEL_REVISION = "2e85a62840ccac27daa451df36c736c4636b8628"
PROMPT = "Text Recognition:"
PIXELS_MAX = 2048 * 28 * 28
JETONS_MAX = 900


def _charger_depuis_source(classe, source: str, **kwargs):
    """Charge un composant Transformers en priorisant le cache local avant Hugging Face."""
    if os.environ.get("OCR_GLM_POIDS") or Path(source).is_dir():
        return classe.from_pretrained(source, local_files_only=True, **kwargs)
    try:
        return classe.from_pretrained(source, revision=MODEL_REVISION, local_files_only=True, **kwargs)
    except OSError:
        return classe.from_pretrained(source, revision=MODEL_REVISION, **kwargs)


def load_model() -> object:
    """Charge le processeur et le modele GLM-OCR (poids ~2,65 Go)."""
    source = os.environ.get("OCR_GLM_POIDS") or MODEL_ID
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    if device.type == "cuda" and os.environ.get("OCR_LIMITE_OCTETS"):
        limite = int(os.environ["OCR_LIMITE_OCTETS"])
        libre, total = torch.cuda.mem_get_info(0)
        hors_allocateur = max(0, total - libre - torch.cuda.memory_reserved(0))
        budget = limite - hors_allocateur - 1
        if budget > 0:
            torch.cuda.set_per_process_memory_fraction(min(budget / total, 1.0), device=0)

    processeur = _charger_depuis_source(AutoProcessor, source)
    kwargs_modele = {"dtype": dtype}
    if device.type == "cuda":
        kwargs_modele.update({"device_map": {"": "cuda:0"}, "attn_implementation": "sdpa"})
    reseau = _charger_depuis_source(GlmOcrForConditionalGeneration, source, **kwargs_modele)
    if device.type != "cuda":
        reseau = reseau.to(device)
    reseau.eval()
    return processeur, reseau, device, dtype


@torch.inference_mode()
def predict(model: object, image: Image.Image) -> str:
    """Transcrit une page manuscrite RGB en texte brut."""
    processeur, reseau, device, dtype = model
    page = masquer_filigrane(image)
    facteur = sqrt(PIXELS_MAX / max(1, page.width * page.height))
    if facteur < 1.0:
        page = page.resize(
            (max(1, int(page.width * facteur)), max(1, int(page.height * facteur))),
            Image.Resampling.LANCZOS,
        )
    messages = [{"role": "user", "content": [{"type": "image", "image": page}, {"type": "text", "text": PROMPT}]}]
    entrees = processeur.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    )
    entrees.pop("token_type_ids", None)
    entrees = entrees.to(device)
    if "pixel_values" in entrees:
        entrees["pixel_values"] = entrees["pixel_values"].to(dtype=dtype)
    sortie = reseau.generate(**entrees, do_sample=False, max_new_tokens=JETONS_MAX)
    reponse = processeur.decode(sortie[0, entrees["input_ids"].shape[1]:], skip_special_tokens=True)
    return nettoyer(reponse)


if __name__ == "__main__":
    m = load_model()
    img = Image.open(sys.argv[1]).convert("RGB")
    print(predict(m, img))
