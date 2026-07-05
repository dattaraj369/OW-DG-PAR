import os
import pickle

import numpy as np
import torch.utils.data as data
from PIL import Image
import cv2
import pandas as pd
import json

from tools.function import get_pkl_rootpath
import torchvision.transforms as T
class MultiModalAttrDataset(data.Dataset):

    def __init__(self, split, args, transform=None, target_transform=None):

        assert args.dataset in ['PA100k', 'RAPV1','RAPV2','PETA','WIDER','RAPzs','PETAzs','UPAR','YCJC','MSP60K'], \
            f'dataset name {args.dataset} is not exist,The legal name is PA100k,RAPV1,RAPV2,PETA,WIDER'
            
        dataset_dir='/data/jinjiandong/datasets/' #Set this to the directory where the dataset is located

        if args.dataset == "MSP60K":

            dataset_root = args.dataset_dir

            csv_file = os.path.join(dataset_root, "msp60k_split.csv")
            split_file = os.path.join(dataset_root, "class_split.json")

            df = pd.read_csv(csv_file)

            with open(split_file, "r") as f:
                class_split = json.load(f)

            seen_attrs = class_split["train_classes"]

            attributes = [
                "Female",
                "Child", "Adult", "Elderly",
                "Fat", "Normal", "Thin",
                "Bald", "Long hair", "Black hair",
                "Hat", "Glasses", "Mask", "Helmet",
                "Scarf", "Gloves",
                "Front", "Back", "Side",
                "Short sleeves", "Long sleeves",
                "Shirt", "Jacket", "Suit",
                "Vest", "Cotton-padded coat",
                "Coat", "Graduation gown",
                "Chef uniform",
                "Trousers", "Shorts", "Jeans",
                "Long skirt", "Short skirt",
                "Dress",
                "Leather shoes", "Casual shoes",
                "Boots", "Sandals", "Other shoes",
                "Backpack", "Shoulder bag",
                "Handbag", "Plastic bag",
                "Paper bag", "Suitcase", "Others",
                "Making a phone call",
                "Smoking",
                "Hands behind back",
                "Arms crossed",
                "Walking",
                "Running",
                "Standing",
                "Riding a bicycle",
                "Riding an scooter",
                "Riding a skateboard"
            ]

            split_df = df[df["split"] == split].reset_index(drop=True)

            attr_cols = [f"attr_{i}" for i in range(57)]

            labels = split_df[attr_cols].values.astype(np.float32)

            labels = labels[:, seen_attrs]

            self.dataset = args.dataset
            self.transform = transform
            self.target_transform = target_transform

            self.root_path = dataset_root

            # self.attributes = [attributes[i] for i in seen_attrs]
            prompt_attributes = [
                f"a pedestrian with attribute {x.lower()}"
                for x in attributes
            ]

            self.attributes = [
                prompt_attributes[i]
                for i in seen_attrs
            ]

            self.attr_id = self.attributes
            self.attr_num = len(self.attributes)

            self.img_id = split_df["image_path"].tolist()

            self.img_num = len(self.img_id)

            self.label = labels
            self.label_all = labels

            self.img_idx = np.arange(self.img_num)
            assert labels.shape[1] == len(seen_attrs)
            print("Seen attrs:", seen_attrs)

            print("MSP60K loaded")
            print("Images:", self.img_num)
            print("Seen attributes:", self.attr_num)
            print("Label shape:", self.label.shape)

            return

        if args.dataset!='RAPzs' and args.dataset!='PETAzs':
            dataset_info = pickle.load(open(dataset_dir+args.dataset+"/pad.pkl", 'rb+'))
        elif args.dataset=='RAPzs':
            dataset_info = pickle.load(open(dataset_dir+'RAPV2'+"/dataset_zs_pad.pkl", 'rb+'))
        elif args.dataset=='PETAzs':
            dataset_info = pickle.load(open(dataset_dir+'PETA'+"/dataset_zs_pad.pkl", 'rb+'))   
        #dataset_info = pickle.load(open('/data/jinjiandong/datasets/yichangjiance/pad.pkl', 'rb+'))

        img_id = dataset_info.image_name
        attr_label = dataset_info.label

        assert split in dataset_info.partition.keys(), f'split {split} is not exist'

        self.dataset = args.dataset
        self.transform = transform
        self.target_transform = target_transform

        self.root_path = dataset_info.root

        self.attr_id = dataset_info.attributes
        self.attr_num = len(self.attr_id)
        self.attributes=dataset_info.attributes
        
        self.img_idx = dataset_info.partition[split]

        if isinstance(self.img_idx, list):
            self.img_idx = self.img_idx[0]
        self.img_num = self.img_idx.shape[0]
        self.img_id = [img_id[i] for i in self.img_idx]

        self.label = attr_label[self.img_idx]
        self.label_all = self.label

    def __getitem__(self, index):
        imgname, gt_label, imgidx = self.img_id[index], self.label[index], self.img_idx[index]
        imgpath = os.path.join(self.root_path, imgname)
        img_pil = Image.open(imgpath)
        
        # img=cv2.imread(imgpath)#112*410,#1108
        # heigth,width = img.shape[0],img.shape[1]   #获取图片的长和宽#255,104
        # n = heigth/224
        # #等比例缩小图片
        # new_heigth = heigth/n 
        # new_width = width/n
        # a,b,c=0,0,0
        # if (new_heigth <=224) and (new_width <=224):
        #     img = cv2.resize(img, (int(new_width), int(new_heigth)))
        #     a = int((224 - new_heigth) / 2)
        #     b = int((224 - new_width) / 2)
        #     change_width=a*2+img.shape[0]
        #     if(change_width<224): 
        #         c=a+224-change_width
        #     elif (change_width==224): 
        #         c=a
        #     else : 
        #         c=a-224+change_width
        #     #cv2.imwrite("saved_image_file\\"+str(1)+".jpg", cv2.copyMakeBorder(img, c,a, b, b, cv2.BORDER_CONSTANT, value=[255, 255, 255]))
        #     #打印保存成功
        #     #print("save {}.jpg successful !".format(1))
        # img_pil=Image.fromarray(cv2.cvtColor(cv2.copyMakeBorder(img, c,a, b, b, cv2.BORDER_CONSTANT, value=[0, 0, 0]), cv2.COLOR_BGR2RGB))
        
        if self.transform is not None:
            img_pil = self.transform(img_pil)

        gt_label = gt_label.astype(np.float32)
        
        if self.target_transform is not None:
            gt_label = self.transform(gt_label)
        
        return img_pil, gt_label, imgname

    def __len__(self):
        return len(self.img_id)

def get_transform(args):
    height = args.height
    width = args.width
    normalize = T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    train_transform = T.Compose([
        T.Resize((height, width)),
        T.Pad(10),
        T.RandomCrop((height, width)),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        normalize,
    ])

    valid_transform = T.Compose([
        T.Resize((height, width)),
        T.ToTensor(),
        normalize
    ])

    return train_transform, valid_transform
