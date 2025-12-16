import os
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoImageProcessor,
    AutoModelForObjectDetection,
    TrainingArguments,
    Trainer
)
from pycocotools.coco import COCO
from PIL import Image

MODEL_NAME = "roboflow/rfdetr-base"
NUM_CLASSES = 16

class COCODataset(Dataset):
    def __init__(self, image_dir, annotation_file, processor):
        self.image_dir = image_dir
        self.coco = COCO(annotation_file)
        self.processor = processor
        self.ids = list(self.coco.imgs.keys())

    def __getitem__(self, idx):
        img_id = self.ids[idx]
        img_info = self.coco.loadImgs(img_id)[0]
        img_path = os.path.join(self.image_dir, img_info["file_name"])
        image = Image.open(img_path).convert("RGB")

        ann_ids = self.coco.getAnnIds(imgIds=img_id)
        annotations = self.coco.loadAnns(ann_ids)

        encoding = self.processor(
            images=image,
            annotations={
                "image_id": img_id,
                "annotations": annotations
            },
            return_tensors="pt"
        )

        return {
            "pixel_values": encoding["pixel_values"].squeeze(),
            "labels": encoding["labels"][0]
        }

    def __len__(self):
        return len(self.ids)


def main():
    processor = AutoImageProcessor.from_pretrained(MODEL_NAME)

    model = AutoModelForObjectDetection.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_CLASSES,
        ignore_mismatched_sizes=True
    )

    train_dataset = COCODataset(
        "dataset/train/images",
        "dataset/train/_annotations.coco.json",
        processor
    )

    val_dataset = COCODataset(
        "dataset/valid/images",
        "dataset/valid/_annotations.coco.json",
        processor
    )

    args = TrainingArguments(
        output_dir="./rfdetr-cars",
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        num_train_epochs=50,
        learning_rate=2e-5,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        fp16=True,
        logging_steps=50,
        remove_unused_columns=False
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=processor
    )

    trainer.train()
    model.save_pretrained("./rfdetr-cars/final")
    processor.save_pretrained("./rfdetr-cars/final")


if __name__ == "__main__":
    main()
