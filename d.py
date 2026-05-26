from datasets import load_dataset

dataset = load_dataset(
    "teknium/OpenHermes-2.5",
    download_mode="reuse_dataset_if_exists"
)

print(dataset)