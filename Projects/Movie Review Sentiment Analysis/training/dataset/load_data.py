from datasets import load_dataset

def get_dataset():
    dataset = load_dataset("stanfordnlp/imdb")

    split = dataset["train"].train_test_split(
        test_size=0.2,
        seed=42,
        stratify_by_column="label"
    )

    train_data = split["train"]
    val_data = split["test"]
    test_data = dataset["test"]

    return train_data, val_data, test_data