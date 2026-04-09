import zipfile

with zipfile.ZipFile("inr_currency_dataset.zip", "r") as zip_ref:
    zip_ref.extractall("dataset")

print("Done!")