import os

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class YOLODataset(Dataset):
    def __init__(self, image_folder, label_folder, transform, label_transform):
        self.image_folder = image_folder
        self.label_folder = label_folder
        self.transform = transform
        self.label_transform = label_transform
        self.img_names = os.listdir(self.image_folder)

    def __len__(self):
        return len(self.img_names)

    def __getitem__(self, index):
        img_name = self.img_names[index]
        img_path = os.path.join(self.image_folder, img_name)
        image = Image.open(img_path).convert("RGB")
        label_name = img_name.split(".")[0] + ".txt"
        label_path = os.path.join(self.label_folder, label_name)
        with open(label_path, "r", encoding="utf-8") as f:
            label_content = f.readline()

        object_infos = label_content.strip().split("\n")
        target = []
        for object_info in object_infos:
            info_list = object_info.strip().split(" ")
            class_id = float(info_list[0])
            center_x = float(info_list[1])
            center_y = float(info_list[2])
            width = float(info_list[3])
            height = float(info_list[4])
            target.extend([class_id,center_x,center_y,width,height])

        target = torch.tensor(target)
        if self.transform is not None:
            image = self.transform(image)
        return image, target

if __name__ == '__main__':
    train_dataset = YOLODataset(r"C:\Users\Administrator\PycharmProjects\yolo_1\demo1\data\tube\train\image",r"C:\Users\Administrator\PycharmProjects\yolo_1\demo1\data\tube\train\label",transforms.Compose([transforms.ToTensor()]),None)
    print(len(train_dataset))
    print(train_dataset[11])