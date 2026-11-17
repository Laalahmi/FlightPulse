
from pathlib import Path
import zipfile
import shutil
import logging

PROJECT_ROOT = Path(__file__).resolve().parents[3]

RAW_DIR = PROJECT_ROOT / "data" / "raw"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

zip_files = sorted(RAW_DIR.glob("*.zip"))

successful = 0
skipped = 0
failed = 0

print(f"Found {len(zip_files)} ZIP files")

for index, zip_path in enumerate(zip_files, start=1):

    # Example: 2025_05.zip -> 2025_05.csv
    output_path = RAW_DIR / f"{zip_path.stem}.csv"
    temp_path = RAW_DIR / f"{zip_path.stem}.csv.part"

    if output_path.exists() and output_path.stat().st_size > 0:
        logging.info(f"SKIPPED: {output_path.name}")
        skipped += 1
        continue

    try:
        with zipfile.ZipFile(zip_path) as archive:

            csv_files = [
                name for name in archive.namelist()
                if name.lower().endswith(".csv")
            ]

            if len(csv_files) != 1:
                raise ValueError(
                    f"Expected one CSV, found {len(csv_files)}"
                )

            with archive.open(csv_files[0]) as source:
                with open(temp_path, "wb") as destination:
                    shutil.copyfileobj(
                        source, destination,
                        length=1024 * 1024
                    )

        # Only rename once extraction is complete
        temp_path.replace(output_path)

        successful += 1

        logging.info(
            f"[{index}/{len(zip_files)}] "
            f"EXTRACTED: {output_path.name}"
        )

    except Exception as error:
        failed += 1
        logging.error(f"FAILED: {zip_path.name}: {error}")

    finally:
        temp_path.unlink(missing_ok=True)

print("\nEXTRACTION COMPLETE")
print(f"Extracted: {successful}")
print(f"Skipped: {skipped}")
print(f"Failed: {failed}")
