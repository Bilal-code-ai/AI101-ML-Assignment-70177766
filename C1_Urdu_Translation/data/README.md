# Dataset: OPUS-100 (English–Urdu)

- **Source:** OPUS-100 Corpus (Helsinki-NLP)
- **Hugging Face:** https://huggingface.co/datasets/Helsinki-NLP/opus-100 (config `en-ur`)
- **Language Pair:** English (en) -> Urdu (ur)
- **Licence:** CC BY 4.0 / Public Web & Subtitles

## Description
OPUS-100 is an English-centric multilingual corpus covering 100 languages. The English-Urdu subset contains ~750,000 raw training sentence pairs, 2,000 validation pairs, and 2,000 test pairs derived from open-source parallel corpora, software localisations, and community subtitles.

## Download & Offline Access
The notebook automatically downloads the dataset via Hugging Face `datasets`:
```python
from datasets import load_dataset
dataset = load_dataset("Helsinki-NLP/opus-100", "en-ur")
```
For offline usage, the cleaned subset is cached locally as `data/opus_en_ur_clean.csv`.
