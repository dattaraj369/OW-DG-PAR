# configs/attribute_groups.py

from configs.attributes import ATTRIBUTES

# Mutually exclusive attribute groups (indices into ATTRIBUTES)
MUTUALLY_EXCLUSIVE_GROUPS = [
    ["Female"],  # gender anchor (binary in practice)
    ["Child", "Adult", "Elderly"],
    ["Fat", "Normal", "Thin"],
    ["Front", "Back", "Side"],
    ["Short sleeves", "Long sleeves"],
    ["Trousers", "Shorts", "Jeans", "Long skirt", "Short skirt", "Dress"],
    ["Walking", "Running", "Standing"],
    [
        "Riding a bicycle",
        "Riding an scooter",
        "Riding a skateboard",
    ],
]

ATTRIBUTE_GROUP_MAP = {
    "Female": "gender",
    "Child": "age",
    "Adult": "age",
    "Elderly": "age",
    "Fat": "body",
    "Normal": "body",
    "Thin": "body",
    "Bald": "head",
    "Long hair": "head",
    "Black hair": "head",
    "Hat": "head",
    "Glasses": "head",
    "Mask": "head",
    "Helmet": "head",
    "Scarf": "head",
    "Gloves": "head",
    "Front": "view",
    "Back": "view",
    "Side": "view",
    "Short sleeves": "upper",
    "Long sleeves": "upper",
    "Shirt": "upper",
    "Jacket": "upper",
    "Suit": "upper",
    "Vest": "upper",
    "Cotton-padded coat": "upper",
    "Coat": "upper",
    "Graduation gown": "upper",
    "Chef uniform": "upper",
    "Trousers": "lower",
    "Shorts": "lower",
    "Jeans": "lower",
    "Long skirt": "lower",
    "Short skirt": "lower",
    "Dress": "lower",
    "Leather shoes": "shoes",
    "Casual shoes": "shoes",
    "Boots": "shoes",
    "Sandals": "shoes",
    "Other shoes": "shoes",
    "Backpack": "bags",
    "Shoulder bag": "bags",
    "Handbag": "bags",
    "Plastic bag": "bags",
    "Paper bag": "bags",
    "Suitcase": "bags",
    "Others": "bags",
    "Making a phone call": "action",
    "Smoking": "action",
    "Hands behind back": "action",
    "Arms crossed": "action",
    "Walking": "locomotion",
    "Running": "locomotion",
    "Standing": "locomotion",
    "Riding a bicycle": "locomotion",
    "Riding an scooter": "locomotion",
    "Riding a skateboard": "locomotion",
}


def _name_to_index(name):
    return ATTRIBUTES.index(name)


def get_mutually_exclusive_index_groups():
    """Return exclusive groups as lists of attribute indices."""
    return [
        [_name_to_index(n) for n in group]
        for group in MUTUALLY_EXCLUSIVE_GROUPS
    ]


def get_attribute_metadata(seen_classes, unseen_classes):
    """
    Build per-attribute metadata dict keyed by index.

    seen_classes / unseen_classes: lists of attribute indices
    """
    seen_set = set(seen_classes)
    exclusive_groups = get_mutually_exclusive_index_groups()

    meta = {}
    for idx, name in enumerate(ATTRIBUTES):
        exclusive_with = []
        for group in exclusive_groups:
            if idx in group:
                exclusive_with = [i for i in group if i != idx]
                break

        meta[idx] = {
            "name": name,
            "group": ATTRIBUTE_GROUP_MAP.get(name, "other"),
            "seen": idx in seen_set,
            "split": "seen" if idx in seen_set else "unseen",
            "exclusive_with": exclusive_with,
        }

    return meta
