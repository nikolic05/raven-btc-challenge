
import asyncio
import json
import unittest

from contextlib import asynccontextmanager
from unittest.mock import patch

from collector import collect


def book_message(update_id):
    return json.dumps({
        "s": "BTCUSDT",
        "u": update_id,
        "b": "60000.00",
        "B": "2.0",
        "a": "60000.01",
        "A": "1.0",
    })


class FakeSocket:
    def __init__(self, messages, completed=None):
        self.messages = iter(messages)
        self.completed = completed

    async def recv(self):
        value = next(self.messages, None)

        if isinstance(value, Exception):
            raise value

        if value is None:
            if self.completed is not None:
                self.completed.set()

            await asyncio.Future()

        return value


class TestCollector(unittest.IsolatedAsyncioTestCase):

    async def test_reconnect_after_timeout(self):
        buffers = {"spot_book": []}
        resumed = asyncio.Event()

        sockets = iter([
            FakeSocket([
                book_message(1),
                TimeoutError("Simulated timeout"),
            ]),
            FakeSocket([
                book_message(2),
            ], completed=resumed),
        ])

        @asynccontextmanager
        async def fake_connect(*args, **kwargs):
            yield next(sockets)

        with patch.object(
            collect.websockets,
            "connect",
            side_effect=fake_connect,
        ) as connection:

            task = asyncio.create_task(
                collect.receive_stream(
                    "spot_book", buffers
                )
            )

            try:
                await asyncio.wait_for(
                    resumed.wait(), timeout=5
                )

                self.assertEqual(
                    connection.call_count, 2
                )

                self.assertEqual(
                    len(buffers["spot_book"]), 2
                )

                self.assertEqual(
                    [
                        row["update_id"]
                        for row in buffers["spot_book"]
                    ],
                    [1, 2],
                )

            finally:
                task.cancel()
                await asyncio.gather(
                    task, return_exceptions=True
                )


if __name__ == "__main__":
    unittest.main()

