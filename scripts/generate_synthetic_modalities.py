"""Create claim-linked synthetic NLP/CV inputs for a reproducible local run.

The reports and images are generated from claim metadata without using the
is_fraud label. Image stress is a noisy rendering of reported damage and
indemnity rank. Inputs are illustrative synthetic records, not field evidence.
"""

from __future__ import annotations

import argparse
import csv
import io
import random
import zipfile
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw


def make_image(crop: str, peril: str, damage: float, seed: int) -> bytes:
    rng = random.Random(seed)
    width, height = 256, 192
    image = Image.new("RGB", (width, height), (166, 207, 228))
    draw = ImageDraw.Draw(image)
    sky = (150, 177, 190) if any(term in peril.lower() for term in ("rain", "flood", "hail")) else (125, 183, 223)
    draw.rectangle((0, 0, width, 72), fill=sky)
    soil_colors = {
        "wheat": (169, 153, 91), "cotton": (111, 142, 74),
        "sugarcane": (88, 135, 69), "jowar": (143, 133, 75),
        "soybean": (103, 139, 78), "gram": (128, 145, 79),
    }
    crop_key = crop.lower()
    field = next((color for name, color in soil_colors.items() if name in crop_key), (128, 143, 78))
    # Render a clear, stylized crop canopy so image evidence is measurable by
    # both the pretrained encoder and transparent color/condition features.
    # A higher reported damage value produces more wilted plants; labels are
    # never used to generate the image.
    damage_fraction = min(1.0, max(0.0, float(damage) / 100.0))
    healthy_colors = {
        "wheat": (72, 151, 54), "cotton": (51, 139, 57),
        "sugarcane": (37, 129, 46), "jowar": (80, 151, 53),
        "soybean": (62, 145, 58), "gram": (88, 152, 57),
    }
    healthy = next((color for name, color in healthy_colors.items() if name in crop_key), (65, 145, 54))
    wilted = (181, 91, 40)
    soil = (86, 81, 63)
    draw.rectangle((0, 53, width, height), fill=soil)
    for row in range(10):
        row_y = 66 + row * 13
        draw.line((0, row_y + 6, width, row_y + 7), fill=(68, 70, 55), width=2)
        for plant in range(15):
            x = 8 + plant * 17 + rng.randint(-2, 2)
            y = row_y + rng.randint(-1, 1)
            visibly_affected = rng.random() < damage_fraction
            plant_color = wilted if visibly_affected else healthy
            stem_color = tuple(max(0, c - 28) for c in plant_color)
            draw.line((x, y + 8, x + rng.randint(-2, 2), y - 6), fill=stem_color, width=3)
            for side in (-1, 1):
                leaf_x = x + side * rng.randint(4, 8)
                leaf_y = y + rng.randint(-8, 1)
                draw.ellipse((leaf_x - 6, leaf_y - 4, leaf_x + 6, leaf_y + 4), fill=plant_color)
            draw.ellipse((x - 5, y - 10, x + 5, y - 3), fill=plant_color)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=88)
    return buffer.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("agriguard_gnn_build"), help="Folder containing the four core CSVs")
    parser.add_argument("--output-dir", type=Path, default=Path("sample_multimodal_inputs"))
    parser.add_argument("--count", type=int, default=2500, help="Number of claims to generate linked reports and images for")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.count < 30:
        parser.error("--count must be at least 30 for the shared train/validation/test split")

    claims = pd.read_csv(args.data_dir / "claims.csv", dtype={"claim_id": str, "farmer_id": str, "assessor_id": str, "zone_id": str})
    farmers = pd.read_csv(args.data_dir / "farmers.csv", dtype={"farmer_id": str})
    assessors = pd.read_csv(args.data_dir / "assessors.csv", dtype={"assessor_id": str})
    zones = pd.read_csv(args.data_dir / "weather_zones.csv", dtype={"zone_id": str})
    if args.count > len(claims):
        parser.error(f"--count cannot exceed source claim count ({len(claims)})")
    selected = claims.sample(n=args.count, random_state=args.seed).reset_index(drop=True)
    farmer_names = farmers.set_index("farmer_id").name.to_dict()
    farmer_acres = farmers.set_index("farmer_id").land_holding_acres.to_dict()
    assessor_names = assessors.set_index("assessor_id").name.to_dict()
    weather = zones.set_index("zone_id").event_type.to_dict()
    # This is a visible, label-blind synthetic cue: generated crop condition
    # reflects reported damage and payout rank, as an actual-loss proxy.
    payout_rank = claims.set_index("claim_id").claimed_payout_amount.rank(pct=True).mul(100).to_dict()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reports_path = args.output_dir / "reports.csv"
    with reports_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["claim_id", "report_text"])
        writer.writeheader()
        for index, row in enumerate(selected.itertuples(index=False)):
            crop = str(row.crop_type)
            peril = str(weather.get(str(row.zone_id), "seasonal weather event"))
            damage = float(row.claimed_damage_pct)
            payout = float(row.claimed_payout_amount)
            acres = float(farmer_acres.get(str(row.farmer_id), 1.0))
            farmer = str(farmer_names.get(str(row.farmer_id), "The insured grower"))
            assessor = str(assessor_names.get(str(row.assessor_id), "The field assessor"))
            report_style = index % 4
            report_text = [
                f"{farmer} reported {damage:.1f}% crop loss in {crop} after {peril}. Claimed indemnity: INR {payout:.2f}. Insured area: {acres:.2f} acres. {assessor} recorded field condition and visible loss.",
                f"Field inspection for {farmer}: crop {crop}; reported damage {damage:.1f} percent; requested payout INR {payout:.2f}; insured acreage {acres:.2f}. Reported cause: {peril}. Assessor: {assessor}.",
                f"The {crop} parcel held by {farmer} was assessed after {peril}. Estimated affected area: {damage:.1f}%. Claimed compensation: INR {payout:.2f} for {acres:.2f} acres. Inspection recorded by {assessor}.",
                f"Claim note: {farmer}; {crop}; {peril}; loss estimate {damage:.1f}%; payout requested INR {payout:.2f}; farm area {acres:.2f} acres. Field assessor {assessor} documented crop condition.",
            ][report_style]
            writer.writerow({
                "claim_id": row.claim_id,
                "report_text": report_text,
            })

    image_zip_path = args.output_dir / "claim_images.zip"
    rng = random.Random(args.seed)
    with zipfile.ZipFile(image_zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        manifest = io.StringIO(newline="")
        writer = csv.DictWriter(manifest, fieldnames=["claim_id", "image_path"])
        writer.writeheader()
        for index, row in enumerate(selected.itertuples(index=False)):
            image_path = f"images/{row.claim_id}.jpg"
            reported_damage = float(row.claimed_damage_pct)
            payout_severity = float(payout_rank.get(row.claim_id, 50.0))
            rendered_damage = min(100.0, max(0.0, 0.45 * reported_damage + 0.55 * payout_severity
                                                   + rng.gauss(0, 4)))
            image_bytes = make_image(
                str(row.crop_type), str(weather.get(str(row.zone_id), "seasonal weather event")),
                rendered_damage, rng.randrange(2**31),
            )
            archive.writestr(image_path, image_bytes)
            writer.writerow({"claim_id": row.claim_id, "image_path": image_path})
        archive.writestr("manifest.csv", manifest.getvalue())
    print(f"Created {len(selected)} linked synthetic claim reports: {reports_path}")
    print(f"Created claim image archive: {image_zip_path}")
    print("These generated inputs use claim and farm facts only, not fraud labels; they are illustrative synthetic records, not field evidence.")


if __name__ == "__main__":
    main()
