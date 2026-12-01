
import asyncio
import json
import logging
import os
import signal
import time
import uuid

from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import websockets

from websockets.exceptions import WebSocketException


# 1. Configuration

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"
LOG_DIR = ROOT / "logs"

SYMBOL = "BTCUSDT"
FLUSH_SECONDS = 30
RECV_TIMEOUT = 15

STREAMS = {
    "spot_book": (
        "binance_spot",
        "bookTicker",
        "wss://stream.binance.com:443/ws/btcusdt@bookTicker",
    ),
    "spot_trade": (
        "binance_spot",
        "aggTrade",
        "wss://stream.binance.com:443/ws/btcusdt@aggTrade",
    ),
    "perp_book": (
        "binance_um",
        "bookTicker",
        "wss://fstream.binance.com/public/ws/btcusdt@bookTicker",
    ),
    "perp_trade": (
        "binance_um",
        "aggTrade",
        "wss://fstream.binance.com/market/ws/btcusdt@aggTrade",
    ),
}


# 2. Parquet schemas

COMMON_FIELDS = [
    ("ts_exchange", pa.int64()),
    ("ts_local", pa.int64()),
    ("ts_transaction", pa.int64()),
    ("symbol", pa.string()),
    ("venue", pa.string()),
]

BOOK_SCHEMA = pa.schema(COMMON_FIELDS + [
    ("update_id", pa.int64()),
    ("bid_px", pa.float64()),
    ("bid_qty", pa.float64()),
    ("ask_px", pa.float64()),
    ("ask_qty", pa.float64()),
])

TRADE_SCHEMA = pa.schema(COMMON_FIELDS + [
    ("agg_id", pa.int64()),
    ("price", pa.float64()),
    ("qty", pa.float64()),
    ("normal_qty", pa.float64()),
    ("first_trade_id", pa.int64()),
    ("last_trade_id", pa.int64()),
    ("is_buyer_maker", pa.bool_()),
])

SCHEMAS = {
    "bookTicker": BOOK_SCHEMA,
    "aggTrade": TRADE_SCHEMA,
}


# 3. Message parsing

def exchange_timestamp(message, key):
    value = message.get(key)
    return int(value) * 1000 if value is not None else None


def parse_message(raw, ts_local, venue, stream):
    message = json.loads(raw)

    if message.get("s") != SYMBOL:
        raise ValueError("Unexpected symbol")

    row = {
        "ts_exchange": exchange_timestamp(message, "E"),
        "ts_local": ts_local,
        "ts_transaction": exchange_timestamp(message, "T"),
        "symbol": message["s"],
        "venue": venue,
    }

    if stream == "bookTicker":
        row.update({
            "update_id": int(message["u"]),
            "bid_px": float(message["b"]),
            "bid_qty": float(message["B"]),
            "ask_px": float(message["a"]),
            "ask_qty": float(message["A"]),
        })

    else:
        if not isinstance(message["m"], bool):
            raise ValueError("Invalid maker flag")

        row.update({
            "agg_id": int(message["a"]),
            "price": float(message["p"]),
            "qty": float(message["q"]),
            "normal_qty": (
                float(message["nq"])
                if "nq" in message else None
            ),
            "first_trade_id": int(message["f"]),
            "last_trade_id": int(message["l"]),
            "is_buyer_maker": message["m"],
        })

    return row


# 4. WebSocket receiver

async def receive_stream(name, buffers):
    venue, stream, url = STREAMS[name]

    retry_delay = 1
    last_received = None

    while True:
        try:
            async with websockets.connect(
                url,
                open_timeout=10,
                close_timeout=2,
                ping_interval=20,
                ping_timeout=20,
            ) as ws:

                logging.info("%s CONNECTED", name)

                first_message = True

                while True:
                    async with asyncio.timeout(RECV_TIMEOUT):
                        raw = await ws.recv()
                        ts_local = time.time_ns() // 1000

                    last_received = ts_local

                    try:
                        row = parse_message(
                            raw, ts_local, venue, stream
                        )
                    except (ValueError, KeyError, TypeError) as exc:
                        logging.warning(
                            "%s PARSE_ERROR: %r", name, exc
                        )
                        continue

                    buffers[name].append(row)
                    retry_delay = 1

                    if first_message:
                        logging.info(
                            "%s FIRST_MESSAGE ts_local=%d",
                            name, ts_local
                        )
                        first_message = False

        except (OSError, TimeoutError, WebSocketException) as exc:
            logging.warning(
                "%s DISCONNECTED last_received=%s "
                "error=%r retry_in=%ds",
                name, last_received, exc, retry_delay
            )

            await asyncio.sleep(retry_delay)
            retry_delay = min(retry_delay * 2, 30)


# 5. Parquet storage

def write_batch(batch):
    for name, rows in batch.items():
        if not rows:
            continue

        venue, stream, _ = STREAMS[name]

        partitions = defaultdict(list)

        for row in rows:
            dt = datetime.fromtimestamp(
                row["ts_local"] // 1_000_000,
                tz=timezone.utc,
            )

            key = (dt.strftime("%Y-%m-%d"), dt.strftime("%H"))
            partitions[key].append(row)

        for (date, hour), partition_rows in partitions.items():
            folder = (
                DATA_DIR / venue / SYMBOL / stream / date / hour
            )

            folder.mkdir(parents=True, exist_ok=True)

            filename = (
                f"part-{partition_rows[0]['ts_local']}-"
                f"{uuid.uuid4().hex[:8]}.parquet"
            )

            final_path = folder / filename
            temp_path = folder / (filename + ".tmp")

            table = pa.Table.from_pylist(
                partition_rows,
                schema=SCHEMAS[stream],
            )

            pq.write_table(
                table,
                temp_path,
                compression="zstd",
            )

            os.replace(temp_path, final_path)


# 6. Periodic writer and stream monitoring

async def writer(buffers, stop_writer):
    totals = {name: 0 for name in STREAMS}

    while True:
        try:
            await asyncio.wait_for(
                stop_writer.wait(),
                timeout=FLUSH_SECONDS,
            )
        except TimeoutError:
            pass

        final_flush = stop_writer.is_set()

        batch = {}

        for name in STREAMS:
            batch[name] = buffers[name]
            buffers[name] = []

        await asyncio.to_thread(write_batch, batch)

        for name, rows in batch.items():
            count = len(rows)
            totals[name] += count

            logging.info(
                "%s SAVED=%d TOTAL=%d",
                name, count, totals[name]
            )

            if count == 0 and not final_flush:
                logging.warning(
                    "%s NO_MESSAGES_IN_BATCH", name
                )

        if final_flush:
            break


# 7. Main application

async def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    logging.Formatter.converter = time.gmtime

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)sZ [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(LOG_DIR / "collector.log"),
        ],
    )

    buffers = {name: [] for name in STREAMS}

    stop = asyncio.Event()
    stop_writer = asyncio.Event()

    loop = asyncio.get_running_loop()

    loop.add_signal_handler(signal.SIGINT, stop.set)
    loop.add_signal_handler(signal.SIGTERM, stop.set)

    logging.info("COLLECTOR_STARTED")

    async with asyncio.TaskGroup() as group:
        receivers = [
            group.create_task(receive_stream(name, buffers))
            for name in STREAMS
        ]

        group.create_task(writer(buffers, stop_writer))

        await stop.wait()

        logging.info("SHUTDOWN_REQUESTED")

        for task in receivers:
            task.cancel()

        await asyncio.gather(
            *receivers, return_exceptions=True
        )

        stop_writer.set()

    logging.info("COLLECTOR_STOPPED")


if __name__ == "__main__":
    asyncio.run(main())

