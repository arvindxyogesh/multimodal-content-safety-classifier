import pandas as pd

from src.data.preprocessing import clean_text, split_dataset


def test_clean_text_basic() -> None:
    raw = "  Hello!!! ### WORLD  "
    assert clean_text(raw) == "hello!!! world"


def test_split_dataset_ratios() -> None:
    labels = ["safe"] * 4 + ["harassment"] * 4 + ["spam_scam"] * 4 + ["hate"] * 4
    df = pd.DataFrame(
        {
            "post_id": [f"p{i}" for i in range(len(labels))],
            "image_path": ["x.png"] * len(labels),
            "text": ["x"] * len(labels),
            "label": labels,
        }
    )

    train_df, val_df, test_df = split_dataset(df, train_size=0.5, val_size=0.25, test_size=0.25, seed=42)
    assert len(train_df) + len(val_df) + len(test_df) == len(df)
