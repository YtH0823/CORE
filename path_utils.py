import os

import yaml


IMAGE_ROOT_KEYS = {
    "sat": "sat_root_dir",
    "osm": "osm_root_dir",
    "stv": "stv_root_dir",
}


def load_config_paths(config_path, version):
    with open(config_path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    paths = {}
    for key, value in config["paths"].items():
        if isinstance(value, str) and "{version}" in value:
            value = value.format(version=version)
        paths[key] = value
    return paths


def build_dataset_paths(paths, version, img_type):
    if img_type not in IMAGE_ROOT_KEYS:
        raise ValueError(f"Unsupported image type: {img_type}")

    root_dir = paths[IMAGE_ROOT_KEYS[img_type]]
    trainset_path = paths["trainset_path"]
    testset_path = paths["testset_path"]

    if version.endswith("-mixed"):
        trainset_path = [trainset_path.replace("-mixed", ""), trainset_path.replace("-mixed", "-photos")]
        testset_path = [testset_path.replace("-mixed", ""), testset_path.replace("-mixed", "-photos")]
        root_dir = [root_dir.replace("-mixed", ""), root_dir.replace("-mixed", "-photos")]

    if version == "all":
        ref_parent = os.path.dirname(root_dir)
        ann_parent = os.path.dirname(os.path.dirname(trainset_path))
        train_filename = os.path.basename(trainset_path)
        test_filename = os.path.basename(testset_path)

        root_basename = os.path.basename(root_dir)
        suffix = root_basename[len(version):] if root_basename.startswith(version) else "-satellite"

        root_dirs = []
        train_paths = []
        test_paths = []
        for ref_dir in sorted(os.listdir(ref_parent)):
            ref_path = os.path.join(ref_parent, ref_dir)
            if not os.path.isdir(ref_path) or not ref_dir.endswith(suffix):
                continue

            city = ref_dir[:-len(suffix)] if suffix else ref_dir
            ann_dir = os.path.join(ann_parent, city)
            train_path = os.path.join(ann_dir, train_filename)
            test_path = os.path.join(ann_dir, test_filename)
            if os.path.exists(train_path) and os.path.exists(test_path):
                root_dirs.append(ref_path)
                train_paths.append(train_path)
                test_paths.append(test_path)
            else:
                print(f"Annotation files not found for city '{city}', skipped.")

        root_dir = root_dirs
        trainset_path = train_paths
        testset_path = test_paths

    return root_dir, trainset_path, testset_path
