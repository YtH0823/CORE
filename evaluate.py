import csv
import json
import os
import re
import time
from math import atan2, cos, radians, sin, sqrt

import numpy as np
import torch
from tqdm import tqdm


def haversine(lat1, lon1, lat2, lon2):
    radius_km = 6371.0
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    c = 2 * atan2(sqrt(a), sqrt(1 - a))
    return radius_km * c


def extract_lat_lon(filename):
    base_name = os.path.basename(filename)
    match = re.match(r"([-+]?[0-9]*\.?[0-9]+),([-+]?[0-9]*\.?[0-9]+)", base_name)
    if match is None:
        raise ValueError(f"Cannot extract latitude/longitude from filename: {filename}")
    return float(match.group(1)), float(match.group(2))


def ensure_parent_dir(path):
    if path:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)


def evaluate_clip(
    model,
    dataloader,
    device,
    output_csv_path=None,
    output_metrics_path=None,
    top_m=100,
):
    model.to(device)
    model.eval()

    image_features_list = []
    text_features_list = []
    image_filenames = []
    text_filenames = []
    texts = []

    print("Encoding images and texts...")
    for batch in tqdm(dataloader, desc="Evaluation"):
        images = batch["image"].to(device, non_blocking=True)
        text_ids = batch["text"].to(device, non_blocking=True)

        with torch.no_grad():
            image_features = model.encode_image(images)
            text_features = model.encode_text(text_ids)

        image_features_list.append(image_features.cpu())
        text_features_list.append(text_features.cpu())
        image_filenames.extend(batch["image_path"])
        text_filenames.extend(batch["image_path"])
        texts.extend(batch["original_text"])

    image_features = torch.cat(image_features_list, dim=0)
    text_features = torch.cat(text_features_list, dim=0)
    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    similarities = image_features @ text_features.t()

    return calculate_retrieval_metrics(
        similarities,
        image_filenames,
        text_filenames,
        texts,
        output_csv_path=output_csv_path,
        output_metrics_path=output_metrics_path,
        top_m=top_m,
    )


def is_panorama(filename):
    return len(os.path.basename(filename).split("_")) > 1


def empty_metrics():
    return {
        "R@1": 0,
        "R@5": 0,
        "R@10": 0,
        "L@50": 0,
        "L@100": 0,
        "L@150": 0,
        "Deviation": 0.0,
        "Count": 0,
    }


def average_metrics(metrics):
    count = metrics["Count"]
    if count == 0:
        return metrics
    return {
        "R@1": metrics["R@1"] / count * 100,
        "R@5": metrics["R@5"] / count * 100,
        "R@10": metrics["R@10"] / count * 100,
        "L@50": metrics["L@50"] / count * 100,
        "L@100": metrics["L@100"] / count * 100,
        "L@150": metrics["L@150"] / count * 100,
        "Deviation": metrics["Deviation"] / count,
        "Count": count,
    }


def update_metrics(metrics, best_match_name, original_name, deviation):
    metrics["Count"] += 1
    metrics["Deviation"] += deviation
    metrics["L@50"] += int(deviation <= 0.05)
    metrics["L@100"] += int(deviation <= 0.10)
    metrics["L@150"] += int(deviation <= 0.15)
    metrics["R@1"] += int(best_match_name == original_name)


def print_metric_block(title, metrics):
    print(f"\n{title}:")
    print(f"R@1: {metrics['R@1']:.2f}%")
    print(f"R@5: {metrics['R@5']:.2f}%")
    print(f"R@10: {metrics['R@10']:.2f}%")
    print(f"L@50: {metrics['L@50']:.2f}%")
    print(f"L@100: {metrics['L@100']:.2f}%")
    print(f"L@150: {metrics['L@150']:.2f}%")
    print(f"Avg Deviation: {metrics['Deviation']:.2f} km")
    print(f"Count: {metrics['Count']}")


def write_metric_block(file, title, metrics):
    file.write(f"{title}:\n")
    for key, value in metrics.items():
        if isinstance(value, float):
            file.write(f"{key}: {value:.2f}\n")
        else:
            file.write(f"{key}: {value}\n")
    file.write("\n")


def calculate_retrieval_metrics(
    similarities,
    image_filenames,
    text_filenames,
    texts,
    output_csv_path=None,
    output_metrics_path=None,
    top_m=100,
):
    overall = empty_metrics()
    panorama = empty_metrics()
    single_view = empty_metrics()
    records = []

    total_samples = len(text_filenames)
    if total_samples == 0:
        raise ValueError("Cannot evaluate an empty dataset.")

    print("Calculating retrieval metrics...")
    start = time.time()

    for text_idx in range(total_samples):
        original_lat, original_lon = extract_lat_lon(text_filenames[text_idx])
        original_name = os.path.basename(text_filenames[text_idx])

        distances = []
        for image_idx, image_filename in enumerate(image_filenames):
            lat, lon = extract_lat_lon(image_filename)
            distances.append((haversine(original_lat, original_lon, lat, lon), image_idx))

        distances.sort(key=lambda item: item[0])
        if top_m and top_m > 0:
            candidate_indices = [idx for _, idx in distances[:top_m]]
        else:
            candidate_indices = [idx for _, idx in distances]

        candidate_scores = similarities[candidate_indices, text_idx].cpu().numpy()
        ranked_local_indices = np.argsort(-candidate_scores)
        ranked_indices = [candidate_indices[idx] for idx in ranked_local_indices]
        best_matches = [os.path.basename(image_filenames[idx]) for idx in ranked_indices]
        best_matches = list(dict.fromkeys(best_matches))

        best_match = best_matches[0]
        if best_match == original_name:
            deviation = 0.0
        else:
            best_idx = ranked_indices[0]
            match_lat, match_lon = extract_lat_lon(image_filenames[best_idx])
            deviation = haversine(original_lat, original_lon, match_lat, match_lon)

        for metrics in (overall, panorama if is_panorama(text_filenames[text_idx]) else single_view):
            update_metrics(metrics, best_match, original_name, deviation)
            metrics["R@5"] += int(original_name in best_matches[:5])
            metrics["R@10"] += int(original_name in best_matches[:10])

        records.append(
            {
                "original_image": original_name,
                "text": texts[text_idx],
                "top_5_matches": best_matches[:5],
                "label": best_match == original_name,
            }
        )

    elapsed = time.time() - start
    print(f"Metric loop time: {elapsed:.2f}s")
    print(f"Average time per sample: {elapsed / total_samples:.4f}s")

    overall = average_metrics(overall)
    panorama = average_metrics(panorama)
    single_view = average_metrics(single_view)

    print_metric_block("Overall Results", overall)
    print_metric_block("Panorama Results", panorama)
    print_metric_block("Single-View Results", single_view)

    if output_metrics_path:
        ensure_parent_dir(output_metrics_path)
        with open(output_metrics_path, "w", encoding="utf-8") as metrics_file:
            write_metric_block(metrics_file, "Overall Results", overall)
            write_metric_block(metrics_file, "Panorama Results", panorama)
            write_metric_block(metrics_file, "Single-View Results", single_view)
        print(f"Metrics saved to {output_metrics_path}")

    if output_csv_path:
        ensure_parent_dir(output_csv_path)
        with open(output_csv_path, "w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(
                csv_file,
                fieldnames=["original_image", "text", "top_5_matches", "label"],
            )
            writer.writeheader()
            for record in records:
                writer.writerow(
                    {
                        "original_image": record["original_image"],
                        "text": record["text"],
                        "top_5_matches": json.dumps(record["top_5_matches"]),
                        "label": record["label"],
                    }
                )
        print(f"Top-5 matches saved to {output_csv_path}")

    return overall["R@1"], overall["R@5"], overall["R@10"]
