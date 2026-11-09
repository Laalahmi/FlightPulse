"""FlightPulse: resumable, bounded-concurrency BTS TranStats monthly downloader.

Run from project root:
    python src/flightpulse/ingestion/download_bts_async.py

Requires: pip install playwright && playwright install chromium
"""
import asyncio
import csv
import io
import logging
import random
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / 'data' / 'raw'
REPORTS = ROOT / 'reports'
RAW.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)
MANIFEST = REPORTS / 'bts_download_manifest.csv'
LOG = REPORTS / 'bts_download.log'
URL = 'https://www.transtats.bts.gov/DL_SelectFields.aspx?QO_fu146_anzr=b0-gvzr&gnoyr_VQ=FGJ'
START = (1987, 10)
END = (2025, 12)
MAX_WORKERS = 12
# Start conservatively; set to 12 only after testing and checking site limits.
ACTIVE_WORKERS = 6
DOWNLOAD_TIMEOUT_MS = 15 * 60 * 1000
NAVIGATION_TIMEOUT_MS = 90 * 1000
MAX_ATTEMPTS = 3
REQUEST_GAP_SECONDS = (8, 15)
EXPECTED_COLUMNS = 109
HEADLESS = False
# Existing valid files in data/raw/ are skipped on restart.
# Files in data/raw/bts/ are never reused.
CONTROL_IDS = {'chkAllVars', 'chkAllGroups', 'chkDownloadZip', 'chkshowNull', 'chkMergeSub', 'chkDocument', 'chkTermDef'}
FIELDS = ['timestamp_utc', 'year', 'month', 'status', 'filename', 'bytes', 'columns', 'attempt', 'error']

logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s', handlers=[logging.StreamHandler(), logging.FileHandler(LOG, encoding='utf-8')])
logger = logging.getLogger('flightpulse')


def months():
    y, m = START
    while (y, m) <= END:
        yield y, m
        m += 1
        if m == 13:
            y, m = y + 1, 1


def validate(path: Path, year: int, month: int):
    """ZIP CRC + 109 distinct headers + first row period; not a full row audit."""
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError('File missing or empty')
    if not zipfile.is_zipfile(path):
        raise ValueError('Expected valid ZIP archive')
    with zipfile.ZipFile(path) as z:
        bad = z.testzip()
        if bad:
            raise ValueError(f'ZIP CRC failure: {bad}')
        members = [n for n in z.namelist() if n.lower().endswith('.csv') and not n.startswith('__MACOSX/')]
        if len(members) != 1:
            raise ValueError(f'Expected one CSV in ZIP, found {len(members)}')
        with z.open(members[0]) as raw:
            with io.TextIOWrapper(raw, encoding='utf-8-sig', newline='') as stream:
                reader = csv.DictReader(stream)
                headers = reader.fieldnames or []
                if len(headers) != EXPECTED_COLUMNS or len(set(headers)) != EXPECTED_COLUMNS:
                    raise ValueError(f'Expected {EXPECTED_COLUMNS} distinct headers; got {len(headers)}')
                if not {'YEAR', 'MONTH', 'FL_DATE'}.issubset(headers):
                    raise ValueError('Required date fields absent')
                first = next(reader, None)
                if first is None or int(first['YEAR']) != year or int(first['MONTH']) != month:
                    raise ValueError('First row does not match requested year/month')
    return len(headers)


async def record(lock, year, month, status, path=None, columns=None, attempt=0, error=''):
    row = {
        'timestamp_utc': datetime.now(timezone.utc).isoformat(),
        'year': year, 'month': month, 'status': status,
        'filename': path.name if path else '',
        'bytes': path.stat().st_size if path and path.exists() else '',
        'columns': columns if columns is not None else '',
        'attempt': attempt, 'error': str(error),
    }
    async with lock:
        new = not MANIFEST.exists() or MANIFEST.stat().st_size == 0
        with MANIFEST.open('a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                writer.writeheader()
            writer.writerow(row)


async def wait_for_fields(page, expected=True):
    await page.wait_for_function(
        """(expected) => {
          const controls = new Set(['chkAllVars','chkAllGroups','chkDownloadZip','chkshowNull','chkMergeSub','chkDocument','chkTermDef']);
          const fields = [...document.querySelectorAll('input[type=checkbox]')].filter(x => !controls.has(x.id));
          return fields.length === 109 && fields.every(x => x.checked === expected);
        }""", arg=expected, timeout=45000)


async def request_one(browser, year, month, destination):
    context = await browser.new_context(accept_downloads=True)
    page = await context.new_page()
    try:
        await page.goto(URL, wait_until='domcontentloaded', timeout=NAVIGATION_TIMEOUT_MS)
        await page.locator('#cboYear').select_option(label=str(year))
        await page.locator('#cboPeriod').select_option(label=datetime(year, month, 1).strftime('%B'))
        await page.locator('#cboGeography').select_option(label='All')

        # The site hides the select-all checkbox; evaluate click invokes its ASP.NET handler.
        if not await page.locator('#chkAllVars').is_checked():
            await page.locator('#chkAllVars').evaluate('(el) => el.click()')
        await wait_for_fields(page)
        if await page.locator('#chkDownloadZip').is_checked():
            await page.locator('#chkDownloadZip').evaluate('(el) => el.click()')

        actual_year = await page.locator('#cboYear option:checked').inner_text()
        actual_month = await page.locator('#cboPeriod option:checked').inner_text()
        if actual_year.strip() != str(year) or actual_month.strip() != datetime(year, month, 1).strftime('%B'):
            raise ValueError(f'Selection changed: {actual_year}/{actual_month}')
        await wait_for_fields(page)
        logger.info('%04d-%02d | Request submitted; waiting for server', year, month)
        async with page.expect_download(timeout=DOWNLOAD_TIMEOUT_MS) as download_event:
            await page.locator('#btnDownload').evaluate('(el) => el.click()')
        download = await download_event.value
        if not download.suggested_filename.lower().endswith('.zip'):
            raise ValueError(f'Unexpected download: {download.suggested_filename}')
        partial = destination.with_name(destination.name + '.part')
        try:
            await download.save_as(partial)
            failure = await download.failure()
            if failure:
                raise RuntimeError(f'Download failed: {failure}')
            columns = await asyncio.to_thread(validate, partial, year, month)
            partial.replace(destination)
        finally:
            partial.unlink(missing_ok=True)
        return columns
    except Exception:
        try:
            await page.screenshot(path=str(REPORTS / f'bts_error_{year}_{month:02d}.png'), full_page=True, timeout=10000)
        except Exception:
            pass
        raise
    finally:
        await context.close()


async def worker(browser, worker_id, assignments, semaphore, manifest_lock):
    for year, month in assignments:
        destination = RAW / f'{year}_{month:02d}.zip'
        if destination.exists():
            try:
                columns = await asyncio.to_thread(validate, destination, year, month)
                logger.info('%04d-%02d | SKIP: existing validated ZIP', year, month)
                await record(manifest_lock, year, month, 'skipped', destination, columns)
                continue
            except Exception as e:
                logger.warning('%04d-%02d | Existing file invalid; replacing: %s', year, month, e)
        # Do not delete the existing file before the new ZIP has been validated.
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                async with semaphore:
                    logger.info('%04d-%02d | Worker %s | attempt %s/%s', year, month, worker_id, attempt, MAX_ATTEMPTS)
                    columns = await request_one(browser, year, month, destination)
                logger.info('%04d-%02d | SUCCESS | %.2f MB', year, month, destination.stat().st_size / 1e6)
                await record(manifest_lock, year, month, 'success', destination, columns, attempt)
                break
            except Exception as e:
                logger.error('%04d-%02d | attempt %s failed: %s', year, month, attempt, e)
                if attempt == MAX_ATTEMPTS:
                    await record(manifest_lock, year, month, 'failed', attempt=attempt, error=e)
                else:
                    await asyncio.sleep(30 * attempt + random.uniform(0, 10))
        await asyncio.sleep(random.uniform(*REQUEST_GAP_SECONDS))


async def main():
    periods = list(months())
    assignments = {m: [] for m in range(1, 13)}
    for year, month in periods:
        assignments[month].append((year, month))
    logger.info('Starting %s monthly exports; max workers=%s; active concurrency=%s; destination=%s', len(periods), MAX_WORKERS, ACTIVE_WORKERS, RAW)
    if ACTIVE_WORKERS > MAX_WORKERS or ACTIVE_WORKERS < 1:
        raise ValueError('ACTIVE_WORKERS must be between 1 and MAX_WORKERS')
    semaphore = asyncio.Semaphore(ACTIVE_WORKERS)
    manifest_lock = asyncio.Lock()
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=HEADLESS)
        try:
            await asyncio.gather(*(worker(browser, month, assignments[month], semaphore, manifest_lock) for month in range(1, 13)))
        finally:
            await browser.close()
    logger.info('Run complete. Inspect %s and %s', MANIFEST, LOG)


if __name__ == '__main__':
    asyncio.run(main())
