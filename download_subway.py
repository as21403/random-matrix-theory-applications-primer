from datetime import date, timedelta
from pathlib import Path
import time
import requests

output_dir = Path("subway_data_2021_2025")
output_dir.mkdir(exist_ok=True)

start_date = date(2021, 4, 1)
end_date = date(2025, 12, 31)

downloaded = 0
skipped_existing = 0
missing_or_failed = 0

current = start_date
with requests.Session() as session:
    session.headers.update({"User-Agent": "subwaydata-bulk-downloader/1.0"})

    while current <= end_date:
        day_str = current.isoformat()
        file_name = f"subwaydatanyc_{day_str}_csv.tar.xz"
        dest_path = output_dir / file_name
        url = f"https://subwaydata.nyc/data/{file_name}"

        if dest_path.exists() and dest_path.stat().st_size > 0:
            skipped_existing += 1
            current += timedelta(days=1)
            continue

        temp_path = dest_path.with_suffix(".part")
        try:
            response = session.get(url, timeout=30, stream=True)
            if response.status_code == 404:
                missing_or_failed += 1
                current += timedelta(days=1)
                continue

            response.raise_for_status()

            with open(temp_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)

            temp_path.replace(dest_path)
            downloaded += 1

            if downloaded % 100 == 0:
                print(f"Downloaded {downloaded} files (latest: {day_str})...")

            time.sleep(0.1)
        except requests.RequestException as exc:
            print(f"Failed {day_str}: {exc}")
            missing_or_failed += 1
            if temp_path.exists():
                temp_path.unlink(missing_ok=True)

        current += timedelta(days=1)

print(
    f"Done. Downloaded: {downloaded}, "
    f"Skipped existing: {skipped_existing}, "
    f"Missing/Failed: {missing_or_failed}"
)
