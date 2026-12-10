# Soumission OCR Challenge — GLM-OCR FP16 (`zai-org/GLM-OCR`)

Pipeline principal retenu pour le Challenge OCR manuscrit.

## Environnement et matériel mesurés

- **Python** : `3.11.17`
- **GPU ** : `NVIDIA Tesla T4` (16 Go VRAM, CUDA 13.0)
- **Poids sur disque** : `2,65 Go`
- **Pic VRAM observé (NVML)** : `4,09 Go` sur `sample`, `4,61 Go` sur `GNHK`

## Scores mesurés sur Tesla T4 (Python 3.11)

| Jeu | WER | CER | Latence médiane | Points /40 |
|---|---:|---:|---:|---:|
| `sample` (9 pages, 2 642 mots) | **9,42 %** | **4,92 %** | **12,31–12,78 s/page** | **33,79–33,89** |
| `GNHK` (40 photos, 2 148 mots) | **21,74 %** | **11,73 %** | **3,616 s/page** | — |

## Installation et exécution

```bash
pip install -r requirements.txt

# Préparer le jeu d'exemple si nécessaire
python ../ocr/ocr-challenge-main/starter_kit/prepare_sample.py \
    --pdf ../ocr/ocr-challenge-main/sample/sample.pdf \
    --docx ../ocr/ocr-challenge-main/sample/sample_ground_truth.docx \
    --out ../ocr/ocr-challenge-main/sample/

# Lancer l'évaluation officielle
python ../ocr/ocr-challenge-main/starter_kit/evaluate.py \
    --submission . \
    --data ../ocr/ocr-challenge-main/sample/ \
    --out results_glm_ocr.json
```

`load_model()` charge les poids `zai-org/GLM-OCR` depuis le cache local Hugging Face (ou les télécharge lors de la passe de préparation si absents, sans accès réseau requis pendant l'évaluation). La variable optionnelle `OCR_GLM_POIDS` permet de pointer vers un dossier de poids local déjà présent sur disque.
