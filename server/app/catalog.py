"""Versioned, read-only system corpus and explicit public-PDF installation.

The HTTP API and Agent cannot invoke the privileged importer. Network fetches
occur only with the administrator's explicit --download CLI flag.
"""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import pymupdf

from research.chunking import build_qa_chunks
from research.pdf_reader import extract_pdf_text
from .config import ROOT, DATA_DIR, MAX_INDEX_PAGES
from .storage import Store, SYSTEM_COLLECTION, encode, now

CATALOG_PATH = ROOT / "catalog" / "system_papers.json"
TRUSTED_PDF_DOMAINS = ("arxiv.org", "aclanthology.org", "mlr.press", "neurips.cc", "openreview.net", "nature.com", "springer.com", "acm.org", "ieee.org", "berkeley.edu", "stanford.edu", "ox.ac.uk", "uva.nl", "nih.gov", "microsoft.com")


def load_catalog():
    return json.loads(CATALOG_PATH.read_text(encoding="utf-8"))


def install_catalog(store: Store) -> dict:
    catalog = load_catalog()
    installed, full_text = 0, 0
    for record in catalog["records"]:
        identifier = record["id"]
        if not identifier.startswith("w") or not identifier[1:].isdigit():
            raise ValueError("Catalog identifier is invalid.")
        paper_id = "system-" + identifier
        source = store.root.parent / "system-papers" / (identifier + ".pdf")
        raw_pdf = source.read_bytes() if source.is_file() else None
        preliminary_digest = hashlib.sha256((encode(record) + (hashlib.sha256(raw_pdf).hexdigest() if raw_pdf else "")).encode()).hexdigest()
        prior = store.one("SELECT sha256,metadata FROM papers WHERE id=?", (paper_id,))
        if prior and prior["sha256"] == preliminary_digest:
            prior_metadata = json.loads(prior["metadata"])
            if "abstract" not in prior_metadata:
                prior_metadata["abstract"] = record.get("abstract", "")
                with store.connect(system_write=True) as db:
                    db.execute("UPDATE papers SET metadata=? WHERE id=?", (encode(prior_metadata), paper_id))
            installed += 1
            full_text += prior_metadata.get("full_text_status") == "full_text"
            continue
        metadata = {k: v for k, v in record.items() if k not in {"abstract", "pdf_candidates"}}
        metadata.update({"catalog_version": catalog["version"], "full_text_status": "abstract" if record.get("abstract") else "metadata", "outline": []})
        metadata["abstract"] = record.get("abstract", "")
        text = "[PAGE 1]\n" + (record.get("abstract") or f"Title: {record['title']}\nAuthors: {', '.join(record['authors'])}\nPublication year: {record['year']}\nDOI: {record.get('doi') or 'not provided'}")
        total_pages = indexed_pages = 1
        content = None
        if source.is_file():
            try:
                content = raw_pdf
                extracted = extract_pdf_text(content, max_pages=MAX_INDEX_PAGES)
                text, total_pages, indexed_pages = extracted.text, extracted.total_pages, extracted.analyzed_pages
                with pymupdf.open(stream=content, filetype="pdf") as doc:
                    metadata["outline"] = [{"level": l, "title": t[:250], "page": p} for l, t, p in doc.get_toc() if 1 <= p <= indexed_pages][:100]
                metadata["full_text_status"] = "full_text"
            except (ValueError, RuntimeError):
                content = None
        metadata["local_pdf_available"] = content is not None
        # Unspecified full-text licenses are not promoted to redistribution
        # permission. PDFs are local downloads, excluded from source/Docker.
        metadata["redistribution_notice"] = "元数据来自 OpenAlex；全文许可请以原始出版页面为准。未明确许可的 PDF 不随源码分发。"
        digest = hashlib.sha256((encode(record) + (hashlib.sha256(content).hexdigest() if content else "")).encode()).hexdigest()
        existing = store.one("SELECT sha256 FROM papers WHERE id=?", (paper_id,))
        if existing and existing["sha256"] == digest:
            installed += 1; full_text += content is not None
            continue
        chunks = build_qa_chunks(text)
        target = store.pdf_dir / (paper_id + ".pdf")
        if content:
            temporary = target.with_suffix(".import")
            temporary.write_bytes(content); temporary.replace(target)
        with store.connect(system_write=True) as db:
            db.execute("""INSERT INTO papers(id,collection_id,title,filename,sha256,text,total_pages,indexed_pages,character_count,created_at,metadata)
                VALUES (?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET title=excluded.title,sha256=excluded.sha256,text=excluded.text,
                total_pages=excluded.total_pages,indexed_pages=excluded.indexed_pages,character_count=excluded.character_count,metadata=excluded.metadata""",
                (paper_id, SYSTEM_COLLECTION, record["title"], identifier + ".pdf", digest, text, total_pages, indexed_pages, len(text), now(), encode(metadata)))
            db.execute("DELETE FROM chunks WHERE paper_id=?", (paper_id,))
            db.executemany("INSERT INTO chunks VALUES (?,?,?,?,?,?)", [(f"{paper_id}:qa:{i:04d}", paper_id, c.page_start, c.page_end, c.section, c.text) for i, c in enumerate(chunks, 1)])
        installed += 1; full_text += content is not None
    return {"papers": installed, "full_text": full_text, "catalog_version": catalog["version"]}


def trusted_url(url: str) -> bool:
    parsed = urlsplit(url)
    host = (parsed.hostname or "").lower()
    return parsed.scheme == "https" and not parsed.username and not parsed.password and parsed.port in {None, 443} and any(host == d or host.endswith("." + d) for d in TRUSTED_PDF_DOMAINS)


async def download_public_pdfs(store: Store):
    destination = store.root.parent / "system-papers"
    destination.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(2)
    async with httpx.AsyncClient(timeout=25, follow_redirects=False, headers={"User-Agent": "PaperPilotResearch/3.0 (local scholarly reading)"}) as client:
        async def download(record):
            target = destination / (record["id"] + ".pdf")
            if target.is_file():
                return True
            async with semaphore:
                for candidate in record.get("pdf_candidates", []):
                    url = candidate
                    try:
                        for _ in range(5):
                            if not trusted_url(url):
                                break
                            async with client.stream("GET", url) as response:
                                if response.is_redirect:
                                    from urllib.parse import urljoin
                                    url = urljoin(url, response.headers.get("location", "")); continue
                                if response.status_code != 200:
                                    break
                                content = bytearray()
                                async for part in response.aiter_bytes():
                                    content.extend(part)
                                    if len(content) > 30 * 1024 * 1024:
                                        raise ValueError("PDF exceeds download limit")
                                if not content.startswith(b"%PDF"):
                                    break
                                with pymupdf.open(stream=bytes(content), filetype="pdf") as document:
                                    if document.needs_pass or document.page_count == 0:
                                        break
                                temporary = target.with_suffix(".download")
                                temporary.write_bytes(content); temporary.replace(target)
                                print("Downloaded: " + record["title"], flush=True)
                                return True
                    except (httpx.HTTPError, ValueError, RuntimeError):
                        continue
                print("Metadata/abstract retained: " + record["title"], flush=True)
                return False
        await asyncio.gather(*(download(record) for record in load_catalog()["records"]))


def main():
    parser = argparse.ArgumentParser(description="Import the immutable system paper catalog; optionally obtain public PDFs.")
    parser.add_argument("--download", action="store_true", help="Explicitly download publicly accessible full texts; no paid API is called.")
    args = parser.parse_args()
    store = Store(DATA_DIR)
    if store.one("SELECT id FROM runs WHERE status IN ('pending','running') LIMIT 1"):
        raise RuntimeError("请先停止活动任务和 API 服务，再维护系统论文库。")
    if args.download:
        asyncio.run(download_public_pdfs(store))
    print(json.dumps(install_catalog(store), ensure_ascii=False))


if __name__ == "__main__":
    main()
