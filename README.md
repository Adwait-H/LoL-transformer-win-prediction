# League of Legends Draft Transformer

This project predicts whether the blue team wins from the ten champions selected
in a professional League of Legends draft.

- Training data: 2019–2024
- Test data: 2025–2026

The model is a one-layer transformer. Its input order is blue top, jungle, mid,
bot, support, followed by the same five positions for red.

Run:

```bash
pip install -r requirements.txt
python preprocess_lol_draft_dataset.py
python train_lol_draft_model.py
```
