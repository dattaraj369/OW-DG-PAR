import os
import json
import pickle
import random
import re
import numpy as np
import pandas as pd
from easydict import EasyDict

random.seed(42)
np.random.seed(42)

ATTRIBUTES = [
    "Female",
    "Child", "Adult", "Elderly",
    "Fat", "Normal", "Thin",
    "Bald", "Long hair", "Black hair", "Hat", "Glasses", "Mask", "Helmet", "Scarf", "Gloves",
    "Front", "Back", "Side",
    "Short sleeves", "Long sleeves", "Shirt", "Jacket", "Suit", "Vest",
    "Cotton-padded coat", "Coat", "Graduation gown", "Chef uniform",
    "Trousers", "Shorts", "Jeans", "Long skirt", "Short skirt", "Dress",
    "Leather shoes", "Casual shoes", "Boots", "Sandals", "Other shoes",
    "Backpack", "Shoulder bag", "Handbag", "Plastic bag", "Paper bag",
    "Suitcase", "Others",
    "Making a phone call", "Smoking", "Hands behind back", "Arms crossed",
    "Walking", "Running", "Standing",
    "Riding a bicycle", "Riding an scooter", "Riding a skateboard"
]

template = "The {age} {gender} {body_type}{hair_accessories}, {orientation} wearing {upper_body} on top{lower_body}{footwear}{carried_items}{actions}."

attr_words = {
    "gender": ['woman', 'man'],

    "age": [
        'child',
        'adult',
        'elderly'
    ],

    "body_type": [
        'with fat body',
        'with normal body',
        'with thin body'
    ],

    "hair_accessories": [
        ', and has bald head',
        ', and has long hair',
        ', and has black hair',
        ', and with hat',
        ', and with glasses',
        ', and with mask',
        ', and with helmet',
        ', and with scarf',
        ', and with gloves'
    ],

    "orientation": [
        'is facing front,',
        'is facing side,',
        'is facing back,'
    ],

    "upper_body": [
        'short sleeves',
        'long sleeves',
        'shirt',
        'jacket',
        'suit up',
        'vest',
        'cotton-padded coat',
        'coat',
        'graduation gown',
        'chef uniform'
    ],

    "lower_body": [
        ', and trousers on bottom',
        ', and shorts on bottom',
        ', and jeans on bottom',
        ', and long skirt on bottom',
        ', and short skirt on bottom',
        ', and dress on bottom'
    ],

    "footwear": [
        ', with leather shoes',
        ', with casual shoes',
        ', with boots',
        ', with sandals',
        ', with other shoes'
    ],

    "carried_items": [
        ', and carrying backpack',
        ', and carrying shoulder bag',
        ', and carrying hand bag',
        ', and carrying plastic bags',
        ', and carrying paper bags',
        ', and carrying suitcase',
        ', and carrying other bag'
    ],

    "actions": [
        ', is calling',
        ', is smoking',
        ', is hands behind back',
        ', is arms crossed',
        ', is walking',
        ', is running',
        ', is standing',
        ', is riding a bicycle',
        ', is riding a scooter',
        ', is riding a skateboard'
    ],
}

group_num = [1, 3, 3, 9, 3, 10, 6, 5, 7, 10]

def generate_sentence(labels):
    sentences = []

    for label in labels:
        attributes = {}

        for g_idx in range(len(group_num)):
            start = sum(group_num[:g_idx])
            end = sum(group_num[:g_idx + 1])

            for attr_idx in range(start, end):
                relative_idx = attr_idx - start
                category = list(attr_words.keys())[g_idx]
                cur_attr_list = attr_words[category]
                attr_word = cur_attr_list[relative_idx]

                if attr_idx == 0:
                    if label[attr_idx]:
                        attributes[category] = cur_attr_list[0]
                    else:
                        attributes[category] = cur_attr_list[1]
                else:
                    if label[attr_idx]:
                        if category in attributes:
                            attributes[category] += (
                                ' and ' +
                                attr_word.replace(', and with ', '')
                                         .replace(', and has ', '')
                                         .replace(', is ', '')
                                         .replace(', and ', '')
                            )
                        else:
                            attributes[category] = attr_word

        for category in attr_words.keys():
            if category not in attributes:
                attributes[category] = ''

        sentences.append(template.format(**attributes))

    return sentences


CSV_PATH = "/users/student/pg/pg23/vaibhav.rathore/dattaraj/msp60k/msp60k_split.csv"
IMAGE_ROOT = "/users/student/pg/pg23/vaibhav.rathore/dattaraj/msp60k/images"
OUTPUT_PKL = "msp_cd_template.pkl"

df = pd.read_csv(CSV_PATH)

train_df = df[df["split"] == "train"].reset_index(drop=True)
test_df = df[df["split"] == "test"].reset_index(drop=True)

attr_cols = [f"attr_{i}" for i in range(57)]

train_names = [
    x.replace("images/", "")
    for x in train_df["image_path"].tolist()
]

test_names = [
    x.replace("images/", "")
    for x in test_df["image_path"].tolist()
]

train_labels = train_df[attr_cols].values.astype(np.float32)
test_labels = test_df[attr_cols].values.astype(np.float32)

dataset = EasyDict()

dataset.description = "msp_cd"
dataset.root = IMAGE_ROOT

dataset.image_name = train_names + test_names
dataset.attributes = ATTRIBUTES

dataset.label = np.concatenate(
    [train_labels, test_labels],
    axis=0
)

sentences = generate_sentence(dataset.label)

dataset.sentences = {
    dataset.image_name[i]: sentences[i]
    for i in range(len(sentences))
}

max_len = 0
unique_words = set()

for sentence in sentences:
    cur_len = len(sentence.split()) + sentence.count(',')
    max_len = max(max_len, cur_len)

    words = re.findall(r'\b\w+\b|[^\w\s]', sentence)
    unique_words.update(words)

dataset.max_length = max_len
dataset.limit_word = list(unique_words)

dataset.partition = EasyDict()

dataset.partition.trainval = np.arange(len(train_names))

dataset.partition.test = np.arange(
    len(train_names),
    len(dataset.image_name)
)

dataset.weight_trainval = np.mean(
    dataset.label[dataset.partition.trainval],
    axis=0
).astype(np.float32)

dataset.weight_test = np.mean(
    dataset.label[dataset.partition.test],
    axis=0
).astype(np.float32)

with open(OUTPUT_PKL, "wb") as f:
    pickle.dump(dataset, f)

print("Saved:", OUTPUT_PKL)
print("Train images:", len(train_names))
print("Test images:", len(test_names))
print("Attributes:", len(dataset.attributes))