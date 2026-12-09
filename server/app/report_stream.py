"""Send the same finalized Markdown used by report preview and export."""

import asyncio


async def stream_report(emit, markdown: str) -> None:
    # Bound the number of events even for long reports. Yield between batches
    # so the polling SSE endpoint can publish content before the run completes.
    chunk_size = max(240, (len(markdown) + 7) // 8)
    for start in range(0, len(markdown), chunk_size):
        if start:
            await asyncio.sleep(.32)
        emit("token", {"text": markdown[start:start + chunk_size]})
